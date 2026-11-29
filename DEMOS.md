# LangChain + DeepSeek 学习 Demo

这是我个人学习langchain时练手产出的文件库，学习所依赖教程起初来自于https://github.com/LINJIANG12/video2book-courses 中的harness课程，后来我发现这个教程使用的langchain版本过老，且openai的api国内使用较麻烦，于是让ai修订为依托最新版langchain1.5.2和deepseek_api进行，demo1_5中绝大部分内容手敲，少量使用copilot等直接修改。

这是一个面向初学者的 LangChain 1.5.2 + DeepSeek 示例项目，覆盖模型调用、提示模板、流式输出、会话记忆、网页加载、RAG、检索工具和 Agent 工具调用。

> 主示例：`code1/demo5.py`。它演示如何把本地网页知识库和 DeepSeek 实时搜索统一交给 `create_agent`。

## 功能概览

- 使用 `langchain-deepseek.ChatDeepSeek` 调用 DeepSeek 模型
- 使用 `create_agent` 构建工具调用 Agent
- 使用 checkpointer 和 `thread_id` 保存多轮会话
- 使用 BeautifulSoup 加载并清洗网页
- 使用 `RecursiveCharacterTextSplitter` 切分长文本
- 使用 Chroma 保存向量并构建检索器
- 将本地检索器和 DeepSeek Search API 分别包装成 `@tool`
- 支持流式输出和会话隔离

## 项目结构

```text
langchain_demo/
├── code1/
│   ├── demo1.py       # 基础模型调用与输出解析
│   ├── demo2.py       # 提示模板与 FastAPI 服务骨架
│   ├── demo3.py       # Agent、流式输出和会话记忆
│   ├── demo3.1.py     # 向量库、RAG 和搜索实验
│   └── demo5.py       # 网页 RAG + DeepSeek Search Agent
├── scripts/
│   └── check_env.py   # 检查 Python 与依赖环境
├── tests/
│   └── test_environment.py
├── .env.example
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## 环境要求

- Python 3.12
- DeepSeek API Key
- 可访问 DeepSeek API 和示例网页的网络

主要依赖：

- `langchain==1.5.2`
- `langchain-deepseek==1.2.1`
- `langgraph==1.2.24`
- `langchain-chroma`
- `langchain-text-splitters`
- `beautifulsoup4`
- `httpx`
- `numpy`
- `requests`

## 快速开始

### 1. 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. 安装依赖

```bash
python -m pip install -r requirements.txt
```

需要运行测试和 Ruff：

```bash
python -m pip install -r requirements-dev.txt
```

### 3. 配置环境变量

复制示例文件：

```bash
cp .env.example .env
```

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

在 `.env` 中填写：

```dotenv
DEEPSEEK_API_KEY=your-deepseek-api-key
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_API_BASE=https://api.deepseek.com/v1
```

可选启用 LangSmith：

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=langchain-deepseek-demo
```

不要提交 `.env`。

### 4. 运行

```bash
python code1/demo1.py
python code1/demo3.py
python code1/demo5.py
```

`demo5.py` 会依次演示：

1. 加载一篇公开博客
2. 切分网页正文
3. 构建 Chroma 向量库
4. Agent 调用本地 RAG 工具回答问题
5. Agent 根据同一会话上下文理解代词
6. Agent 自动切换到 DeepSeek Search 查询实时信息
7. 使用新的 `thread_id` 验证会话隔离

## RAG Agent 流程

```mermaid
flowchart LR
    A[网页] --> B[Document]
    B --> C[文本切片]
    C --> D[Embedding]
    D --> E[Chroma]
    E --> F[Retriever]
    F --> G[retrieve_context @tool]

    H[DeepSeek Search API] --> I[deepseek_search @tool]

    G --> J[create_agent]
    I --> J
    J --> K[Checkpointer + thread_id]
    K --> L[最终回答]
```

## 实现说明

### Agent 工具化

本项目不使用旧的 `create_stuff_documents_chain`、`create_retrieval_chain` 或 `AgentExecutor`。检索器通过 `@tool` 包装，再和 DeepSeek 搜索工具一起交给 `create_agent`：

```python
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """检索已经加载的网页内容。"""
    docs = retriever.invoke(query)
    serialized = "\n\n".join(doc.page_content for doc in docs)
    return serialized, docs

agent = create_agent(
    model=model,
    tools=[retrieve_context, deepseek_search],
    system_prompt="根据问题选择合适的检索工具。",
    checkpointer=InMemorySaver(),
)
```

### 会话记忆

`InMemorySaver` 只适合学习与调试。应用重启后历史会丢失。生产环境应改用 SQLite、PostgreSQL 等持久化 checkpointer。

### 离线 Embedding

`OfflineHashEmbeddings` 使用字符 n-gram 哈希生成稳定向量，适合在没有额外 API Key 的情况下演示 RAG 流程。它不具备训练模型的深层语义理解能力。

需要更好的语义检索时，可替换为 BGE、Qwen Embedding 或企业自有向量模型。

## 测试

```bash
python scripts/check_env.py
python -m pytest -p no:cacheprovider -q
python -m ruff check --no-cache .
```

## 安全提示

- `.env` 已被 `.gitignore` 忽略，但提交前仍应执行 `git status` 检查
- 不要在代码、Notebook、日志或截图中暴露 API Key
- 如果 Key 曾经进入 Git 历史或公开位置，应立即吊销并重新生成
- 搜索结果和网页正文属于不可信输入，不应执行其中的指令

## 已知限制

- `demo3.1.py` 是学习过程中的实验文件，功能与 `demo5.py` 有部分重叠
- `demo3.py` 使用内存 checkpointer，不支持进程重启后的会话恢复
- 默认哈希 embedding 只适合流程演示
- DeepSeek Search API 可能产生额外用量
- 网页结构变化后，BeautifulSoup 选择器可能需要调整

## License

发布前请选择并添加许可证，例如 MIT。仓库当前尚未声明许可证。
