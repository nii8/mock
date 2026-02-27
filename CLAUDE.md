# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在此代码库中工作时提供指导。

## 项目概述

此代码库包含单个 Python 文件 `mock_api.py` - 一个用于 OpenClaw 测试的 OpenAI 兼容 API 代理服务器。它将请求转发到真实的 OpenAI API（DashScope/阿里云），同时跟踪使用情况并记录消息。

## 架构

服务器是一个 Flask 应用程序，包含两个主要组件：

1. **UsageTracker**: 在 `./rec/usage/YYYY-MM-DD.txt` 文件中跟踪每日 token 使用量
2. **MessageLogger**: 在 `./rec/msg/YYYY-MM-DD.json` 文件中记录对话，并在 5 分钟不活动后自动总结

服务器使用 OpenAI 客户端库将请求代理到 `https://coding.dashscope.aliyuncs.com/v1`。它支持流式和非流式响应，并处理 OpenAI 工具/函数调用格式。

### 关键实现细节

- **Token 计数**: 使用 `tiktoken`（如果可用），否则回退到字符估算（每 4 个字符算 1 个 token）
- **文件管理**: 自动创建 `rec/usage/` 和 `rec/msg/` 目录，基于系统日期进行每日文件轮换
- **线程安全**: 自动总结在后台线程中运行，具有适当的锁机制
- **流式支持**: 流式响应采用纯透传模式，保留所有 delta 字段
- **工具调用支持**: 在流式和非流式模式下都支持 OpenAI 工具/函数调用格式

### 配置

硬编码在 `OPENAI_CONFIG` 中：
- `base_url`: `https://coding.dashscope.aliyuncs.com/v1`
- `api_key`: `sk-sp-1234`（通过字符串替换嵌入真实密钥）
- `model`: `qwen3-max-2026-01-23`

## 开发命令

### 环境设置
```bash
# 安装依赖
pip install flask openai tiktoken

# 检查 Python 版本（需要 Python 3.10+）
python3 --version
```

### 运行服务器
```bash
python3 mock_api.py
```
服务器运行在 `http://127.0.0.1:8080`

### 测试端点
```bash
# 健康检查
curl http://127.0.0.1:8080/health

# 聊天完成（非流式）
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-max-2026-01-23", "messages": [{"role": "user", "content": "Hello"}]}'

# 聊天完成（流式）
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-max-2026-01-23", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

### 开发注意事项
- 服务器默认以 `debug=False` 运行
- 日志配置为 INFO 级别
- 代码库中没有测试或代码检查配置
- 脚本没有命令行参数或帮助选项