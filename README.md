# LangChain + DeepSeek FastAPI 项目

这是我个人学习langchain时练手产出的文件库，学习所依赖教程起初来自于https://github.com/LINJIANG12/video2book-courses 中的harness课程，后来我发现这个教程使用的langchain版本过老，且openai的api国内使用较麻烦，于是让ai修订为依托最新版langchain1.5.2和deepseek_api进行，demo1_5中绝大部分内容手敲，少量使用copilot等直接修改。


这是一个由 `code1` 学习 demo 整理而成的完整示例项目。它复用项目已有的
Python 虚拟环境，提供翻译、带会话记忆的 Agent 问答、本地 RAG 检索和 SSE
流式输出。

## 功能

- DeepSeek 模型调用与 LangSmith 追踪
- 带可选历史消息的翻译接口
- LangGraph Agent 与 `session_id` 会话隔离
- 本地知识库 RAG：JSONL、文本切分、Chroma、检索工具
- FastAPI 同步接口、SSE 流式接口和 Swagger 文档
- 可选的 DeepSeek Search 实时搜索工具
- 不调用外部模型的自动化测试

## 架构

```mermaid
flowchart LR
    A[FastAPI] --> B[TranslationService]
    A --> C[AgentService]
    B --> D[ChatDeepSeek]
    C --> E[LangGraph Agent]
    C --> F[Local RAG Tool]
    C --> G[Optional Search Tool]
    F --> H[Chroma + Hash Embeddings]
    E --> I[InMemorySaver + session_id]
```

## 项目结构

```text
langchain_demo/
├── app/
│   ├── config.py          # 环境变量和应用配置
│   ├── llm.py             # DeepSeek 模型创建
│   ├── schemas.py         # 请求与响应模型
│   ├── knowledge.py       # 文档加载、切分和 Chroma 检索
│   ├── tools.py           # 可选实时搜索工具
│   ├── services.py        # 翻译和 Agent 业务逻辑
│   ├── main.py            # FastAPI 应用与接口
│   └── data/
│       └── knowledge.jsonl
├── code1/                 # 原始学习 demo
├── scripts/check_env.py
├── tests/
├── run.ps1
├── .env.example
└── requirements.txt
```

## 快速启动

无需重建环境，直接复用 `.venv`：

```powershell
Set-Location 'D:\langchain_demo'
.\run.ps1
```

也可以手动启动：

```powershell
Set-Location 'D:\langchain_demo'
& '.\.venv\Scripts\python.exe' -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

启动后访问：

- 服务：`http://127.0.0.1:8000`
- Swagger：`http://127.0.0.1:8000/docs`
- 健康检查：`http://127.0.0.1:8000/health`

## 接口示例

### 健康检查

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/health'
```

### 翻译

```powershell
$body = @{
    text = '你吃了吗'
    target_language = '意大利语'
    history = @()
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri 'http://127.0.0.1:8000/translate' `
    -ContentType 'application/json' `
    -Body $body
```

### Agent 问答

同一个 `session_id` 会共享历史，不同 `session_id` 会隔离会话：

```powershell
$body = @{
    message = '这个项目怎么启动？'
    session_id = 'local-demo'
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri 'http://127.0.0.1:8000/agent/chat' `
    -ContentType 'application/json' `
    -Body $body
```

响应中的 `sources` 会列出本次 RAG 检索命中的项目文档。

### 流式输出

```powershell
curl.exe -N -X POST 'http://127.0.0.1:8000/agent/chat/stream' `
    -H 'Content-Type: application/json' `
    -d '{"message":"解释一下本地 RAG","session_id":"stream-demo"}'
```

流式接口返回 `session`、`token`、`done` 或 `error` 事件。

## 配置

项目读取根目录的 `.env`。主要配置见 `.env.example`：

```dotenv
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_API_BASE=https://api.deepseek.com/v1

RAG_TOP_K=3
DEEPSEEK_SEARCH_ENABLED=false
```

启用 LangSmith 时设置：

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=langchain-deepseek-demo
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

`.env` 已被 Git 忽略。不要将真实密钥写入源码、日志或提交记录。

## 扩展知识库

编辑 `app/data/knowledge.jsonl`，每行一个 JSON 对象：

```json
{"title":"标题","source":"来源标识","content":"知识内容"}
```

Agent 使用离线哈希向量完成演示检索。如需更好的语义效果，可以将
`OfflineHashEmbeddings` 替换为 BGE、Qwen Embedding 或其他正式向量模型。

## 测试与检查

```powershell
Set-Location 'D:\langchain_demo'
& '.\.venv\Scripts\python.exe' scripts\check_env.py
& '.\.venv\Scripts\python.exe' -m pytest -p no:cacheprovider -q
& '.\.venv\Scripts\python.exe' -m ruff check --no-cache app tests scripts
```

测试使用假服务，不会调用 DeepSeek 或 LangSmith，也不消耗 API 额度。

## 学习 Demo

原始 demo 说明位于 [DEMOS.md](DEMOS.md)，代码仍位于 `code1/`：

- `demo1.py`：基础模型调用
- `demo2.py`：提示模板与消息历史
- `demo3.py`：Agent、会话记忆和流式输出
- `demo3.1.py`：RAG 与搜索实验
- `demo5.py`：网页 RAG + DeepSeek Search Agent

## 已知限制

- `InMemorySaver` 在服务重启后丢失会话历史
- 离线哈希向量只用于演示 RAG 流程
- 实时搜索默认关闭，开启后会产生额外 API 用量
- 生产部署应使用持久化 checkpointer、鉴权、限流和密钥管理系统
