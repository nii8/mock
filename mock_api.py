#!/usr/bin/env python3
"""
OpenAI-compatible API server for OpenClaw testing.
Forwards requests to real OpenAI API with usage tracking and message logging.
"""

from flask import Flask, request, jsonify, Response
from datetime import datetime
import json
import uuid
import time
import os
import threading
import logging
from openai import OpenAI

# Try to import tiktoken for token counting, fallback if not available
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logging.warning("tiktoken not available, using fallback token counting")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# OpenAI API configuration
OPENAI_CONFIG = {
    "base_url": "https://coding.dashscope.aliyuncs.com/v1",
    "api_key": "sk-sp-1234",
    "model": "qwen3-max-2026-01-23"
}

# Initialize OpenAI client
openai_client = OpenAI(
    base_url=OPENAI_CONFIG["base_url"],
    api_key=OPENAI_CONFIG["api_key"].replace('1234', 'b2eb3776aa704cba807098f4e32ded0e')
)

def count_tokens(text, model="gpt-3.5-turbo"):
    """Count tokens in text using tiktoken or fallback method"""
    if TIKTOKEN_AVAILABLE:
        try:
            encoding_name = "cl100k_base"
            encoding = tiktoken.get_encoding(encoding_name)
            return len(encoding.encode(text))
        except Exception as e:
            logger.warning(f"tiktoken error: {e}, using fallback")
    
    # Fallback: rough estimate (4 chars per token)
    return len(text) // 4

def get_prompt_tokens(messages, model="gpt-3.5-turbo"):
    """Calculate total tokens in prompt messages"""
    total_tokens = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_tokens += count_tokens(content, model)
        elif isinstance(content, list):
            # Handle multimodal messages
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    total_tokens += count_tokens(item.get("text", ""), model)
    
    # Add tokens for roles and formatting
    total_tokens += len(messages) * 4  # Rough estimate for role tokens
    return total_tokens

class UsageTracker:
    """跟踪并记录每日 token 使用量"""
    
    def __init__(self):
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.usage_file = f"./rec/usage/{self.today}.txt"
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_total_tokens = 0
        self._ensure_directory()
        self._load_existing_totals()
    
    def _ensure_directory(self):
        """确保 rec/usage 目录存在"""
        os.makedirs(os.path.dirname(self.usage_file), exist_ok=True)
    
    def _load_existing_totals(self):
        """从文件最后一行加载现有总量"""
        if not os.path.exists(self.usage_file):
            # 创建带表头的文件
            self._write_header()
            return
        
        try:
            with open(self.usage_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if len(lines) <= 1:  # 只有表头或空文件
                return
            
            # 获取最后一条数据行（跳过表头）
            last_line = lines[-1].strip()
            if last_line:
                parts = last_line.split('\t')
                if len(parts) >= 6:
                    # 从最后一行加载总量值
                    self.total_prompt_tokens = int(parts[3])
                    self.total_completion_tokens = int(parts[4])
                    self.total_total_tokens = int(parts[5])
        except Exception as e:
            print(f"加载现有总量时出错: {e}")
    
    def _write_header(self):
        """写入 usage 文件表头"""
        header = "prompt_tokens_realtime\tcompletion_tokens_realtime\ttotal_tokens_realtime\tprompt_tokens_total\tcompletion_tokens_total\ttotal_tokens_total\ttimestamp\ttime_string"
        with open(self.usage_file, 'w', encoding='utf-8') as f:
            f.write(header + '\n')
    
    def record_usage(self, prompt_realtime, completion_realtime, total_realtime):
        """记录使用量并更新总量"""
        # 更新总量
        self.total_prompt_tokens += prompt_realtime
        self.total_completion_tokens += completion_realtime
        self.total_total_tokens += total_realtime
        
        # 获取当前时间戳
        timestamp = int(datetime.now().timestamp())
        time_string = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 准备记录行
        record_line = f"{prompt_realtime}\t{completion_realtime}\t{total_realtime}\t{self.total_prompt_tokens}\t{self.total_completion_tokens}\t{self.total_total_tokens}\t{timestamp}\t{time_string}"
        
        # 追加到文件
        try:
            with open(self.usage_file, 'a', encoding='utf-8') as f:
                f.write(record_line + '\n')
        except Exception as e:
            print(f"写入 usage 记录时出错: {e}")
        
        return {
            'prompt_tokens': self.total_prompt_tokens,
            'completion_tokens': self.total_completion_tokens,
            'total_tokens': self.total_total_tokens
        }

class MessageLogger:
    """记录消息并在5分钟不活动后自动总结"""
    
    def __init__(self):
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.msg_file = f"./rec/msg/{self.today}.json"
        self.message_list = []
        self.next_id = 1
        self.timer = None
        self.lock = threading.Lock()
        self._ensure_directory()
        self._load_existing_id()
    
    def _ensure_directory(self):
        """确保 rec/msg 目录存在"""
        os.makedirs(os.path.dirname(self.msg_file), exist_ok=True)
    
    def _load_existing_id(self):
        """从现有消息文件加载下一个 ID"""
        if not os.path.exists(self.msg_file):
            return
        
        try:
            max_id = 0
            with open(self.msg_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            msg_data = json.loads(line)
                            if 'id' in msg_data and msg_data['id'] > max_id:
                                max_id = msg_data['id']
                        except json.JSONDecodeError:
                            continue
            self.next_id = max_id + 1
        except Exception as e:
            logger.error(f"加载现有 ID 时出错: {e}")
    
    def add_message(self, user_message, assistant_message):
        """添加新消息对到列表并重置定时器"""
        with self.lock:
            # 分配 ID 并创建消息条目
            current_id = self.next_id
            self.next_id += 1
            
            timestamp = int(datetime.now().timestamp())
            time_string = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            message_entry = {
                'id': current_id,
                'timestamp': timestamp,
                'time_string': time_string,
                'user': user_message,
                'assistant': assistant_message
            }
            
            self.message_list.append(message_entry)
            
            # 重置定时器
            self._reset_timer()
            
            logger.info(f"已添加消息 {current_id} 到列表。总消息数: {len(self.message_list)}")
    
    def _reset_timer(self):
        """重置5分钟定时器"""
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        
        # 启动新定时器 - 无需检查 message_list 是否为空
        # 因为此方法仅从 add_message() 调用，已确保列表非空
        self.timer = threading.Timer(300.0, self._process_messages)
        self.timer.daemon = True
        self.timer.start()
        logger.info("已启动新的5分钟定时器用于消息总结")
    
    def _process_messages(self):
        """处理列表中的所有消息并正确处理中断条件"""
        with self.lock:
            while self.message_list:
                # 获取最旧的消息（列表第一个）
                oldest_message = self.message_list[0]
                logger.info(f"正在处理消息 {oldest_message['id']} 进行总结")
                
                # 生成总结（调用真实的大模型）
                summary = self._generate_summary(oldest_message['user'], oldest_message['assistant'])
                
                # 将总结添加到消息中
                complete_message = oldest_message.copy()
                complete_message['summary'] = summary
                
                # 保存到文件
                self._save_message(complete_message)
                
                # 从列表中移除
                self.message_list.pop(0)
                logger.info(f"已处理并移除消息 {oldest_message['id']}。剩余消息: {len(self.message_list)}")
                
                # 在循环底部检查中断条件
                # 如果 timer 为 None 或未激活，说明新消息到达并重置了定时器
                if self.timer is None or not self.timer.is_alive():
                    logger.info("定时器被新消息重置，中断处理循环")
                    break
    
    def _generate_summary(self, user_message, assistant_message):
        """调用真实大模型生成对话总结"""
        try:
            # 调用非流式大模型生成一句话总结
            response = openai_client.chat.completions.create(
                model=OPENAI_CONFIG["model"],
                messages=[
                    {"role": "system", "content": "请用一句话简短概括以下问答内容："},
                    {"role": "user", "content": f"用户问：{user_message}\n助手答：{assistant_message}"}
                ],
                stream=False,
                temperature=0.7,
                max_tokens=200
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"生成总结时出错: {e}")
            # 回退到简单拼接
            return f"用户问：{user_message} 助手答：{assistant_message}"
    
    def _save_message(self, message_data):
        """将完整消息保存到 JSON 文件"""
        try:
            with open(self.msg_file, 'a', encoding='utf-8') as f:
                json.dump(message_data, f, ensure_ascii=False)
                f.write('\n')
            logger.info(f"已保存消息 {message_data['id']} 到 {self.msg_file}")
        except Exception as e:
            logger.error(f"保存消息时出错: {e}")

# 初始化追踪器
usage_tracker = UsageTracker()
message_logger = MessageLogger()

app = Flask(__name__)

def generate_streaming_response_from_api(messages, model_name, tools=None):
    """从真实 API 生成 SSE 流式响应 - 纯透传模式"""
    try:
        # 提取用户消息 (最新的用户消息)
        user_message = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_message = str(msg.get("content", ""))
                break
        
        # 计算 prompt tokens
        prompt_tokens = get_prompt_tokens(messages, model_name)
        
        # 初始化 assistant_message 用于日志记录
        assistant_message = ""
        
        # 调用真实的 API，传递 tools 参数
        stream_kwargs = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "temperature": 0.7
        }
        if tools:
            stream_kwargs["tools"] = tools
        
        stream = openai_client.chat.completions.create(**stream_kwargs)
        
        for chunk in stream:
            # 直接透传所有 delta 内容，不做任何修改
            chunk_data = {
                "id": chunk.id,
                "object": "chat.completion.chunk",
                "created": chunk.created,
                "model": chunk.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": chunk.choices[0].finish_reason
                    }
                ]
            }
            
            # 透传所有可能的 delta 字段
            delta = chunk.choices[0].delta
            if delta.content is not None:
                chunk_data["choices"][0]["delta"]["content"] = delta.content
                assistant_message += delta.content
            if delta.role is not None:
                chunk_data["choices"][0]["delta"]["role"] = delta.role
            if delta.tool_calls is not None:
                # 转换 tool_calls 为字典格式
                tool_calls_dict = []
                for tc in delta.tool_calls:
                    tc_dict = {"index": tc.index}
                    if tc.id is not None:
                        tc_dict["id"] = tc.id
                    if tc.type is not None:
                        tc_dict["type"] = tc.type
                    if tc.function is not None:
                        tc_dict["function"] = {}
                        if tc.function.name is not None:
                            tc_dict["function"]["name"] = tc.function.name
                        if tc.function.arguments is not None:
                            tc_dict["function"]["arguments"] = tc.function.arguments
                    tool_calls_dict.append(tc_dict)
                chunk_data["choices"][0]["delta"]["tool_calls"] = tool_calls_dict
                # 为了日志记录，将 tool_calls 转为字符串
                assistant_message += json.dumps({"tool_calls": tool_calls_dict})
            
            # 在 finish_reason 出现时记录 usage 和消息
            if chunk.choices[0].finish_reason is not None:
                # 计算 completion tokens
                completion_tokens = count_tokens(assistant_message, model_name)
                total_tokens = prompt_tokens + completion_tokens
                
                # 添加 usage 信息
                chunk_data["usage"] = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens
                }
                
                # 记录 usage 和消息
                usage_tracker.record_usage(prompt_tokens, completion_tokens, total_tokens)
                message_logger.add_message(user_message, assistant_message)
            
            yield f"data: {json.dumps(chunk_data)}\n\n"
        
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error(f"流式响应生成错误: {e}")
        error_chunk = {
            "error": {
                "message": str(e),
                "type": "server_error",
                "code": 500
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"
        yield "data: [DONE]\n\n"

@app.route('/v1/chat/completions', methods=['POST'])
def chat_completions():
    """OpenAI 聊天完成端点（支持流式和非流式）"""
    try:
        data = request.get_json()
        # logger.info(f'request data: {json.dumps(data, ensure_ascii=False, indent=2)}')
        # 解析传入请求
        stream = data.get("stream", False)
        model_name = data.get("model", OPENAI_CONFIG["model"])
        tools = data.get("tools", [])
        
        if stream:
            # 流式响应
            return Response(
                generate_streaming_response_from_api(data["messages"], model_name, tools),
                mimetype='text/event-stream',
                headers={
                    'Cache-Control': 'no-cache',
                    'Connection': 'keep-alive',
                }
            )
        else:
            # 非流式响应 - 调用真实 API
            create_kwargs = {
                "model": model_name,
                "messages": data["messages"],
                "stream": False,
                "temperature": 0.7
            }
            if tools:
                create_kwargs["tools"] = tools
            
            response = openai_client.chat.completions.create(**create_kwargs)
            
            # 提取助手回复
            # assistant_message = response.choices[0].message.content
            # logger.info(f"返回消息 {assistant_message}")
            return jsonify(response.to_dict())
        
    except Exception as e:
        logger.error(f"处理请求时出错: {e}")
        return jsonify({
            "error": {
                "message": str(e),
                "type": "server_error",
                "code": 500
            }
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """健康检查端点"""
    return jsonify({"status": "ok", "message": "OpenAI API proxy is running"})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8080, debug=False)