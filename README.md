# 知库 · AI Agent 智能问答助手

基于 FastAPI + LangChain ReAct Agent + RAG 的企业私有知识库智能问答助手。项目支持上传企业制度、规范等文档（TXT / PDF），通过 ReAct Agent 自主调用知识库检索、联网搜索与计算器工具回答问题，并给出可追溯的来源标注（文件名、页码、片段）。默认使用本地 Ollama 大模型，也支持零配置的离线检索演示与优雅降级。

## 功能特性

- **文档入库**：TXT（UTF-8 / GB18030）与 PDF 上传、解析、去重、语义切分（SemanticChunker），保留文件名、页码与分块元数据
- **混合检索**：向量检索（Ollama `bge-m3` + Milvus，或离线 hash 向量 + SQLite）+ 关键词 / IDF 重排；阈值、Top-K、上下文条数均可配置
- **ReAct Agent**：基于 LangChain ReAct Agent 自主决策调用 `search_knowledge_base`、`search_web`、`calculator` 工具，支持多轮追问与指代消解
- **双模式问答**：`Agent` 模式（智能体自主决策）与 `RAG 直答` 模式（直接检索生成）
- **联网搜索（可选）**：接入 DeepSeek Search API，API Key 仅从系统环境变量读取，不写入 `.env`、代码或仓库
- **多轮记忆**：会话历史与消息持久化到 SQL，带窗口化上下文
- **优雅降级**：本地模型不可用或回答退化时，自动回退为知识库检索摘录，服务不中断
- **来源标注**：回答附带知识库片段与网页来源，便于溯源和核验
- **Web 界面**：内置中文问答页面，启动后自动打开浏览器；同时提供 OpenAPI 文档
- **安全设计**：可选 `X-API-Key` 鉴权、上传大小限制、提示词注入防护、计算器安全求值、敏感配置不入库

## 技术栈

| 层次 | 选型 |
| --- | --- |
| 后端服务 | Python 3.11/3.12、FastAPI、Uvicorn、Pydantic Settings |
| 智能体 | LangChain 1.x、LangGraph、ReAct Agent、CO-STAR 提示词 |
| 本地大模型 | Ollama（默认 `qwen2.5:1.5b`） |
| Embedding | Ollama `bge-m3`（完整模式）/ 确定性 hash 编码（离线模式） |
| 向量存储 | Milvus 2.5（完整模式）/ SQLite BLOB（离线模式） |
| 元数据与记忆 | SQLAlchemy + SQLite（可选 MySQL） |
| 前端 | 原生 HTML / CSS / JavaScript |
| 测试 | `unittest`（24 个用例，离线运行） |
| 部署 | Docker Compose（etcd + MinIO + Milvus） |

## 快速开始

### 方式一：零配置体验（无需 Docker / Milvus / 嵌入模型）

要求 Python 3.11 或 3.12。在项目目录双击 `start.cmd`，或手动执行：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python launch.py
```

默认配置为 `EMBED_PROVIDER=hash`、`VECTOR_BACKEND=local`、`LLM_MODE=ollama`，数据保存在 `./data`（SQLite）。

- 未安装或未启动 Ollama 时服务仍可启动，问答会自动降级为知识库检索摘录；
- 安装 [Ollama](https://ollama.com/) 并执行 `ollama pull qwen2.5:1.5b` 后，即可使用完整的 Agent 对话能力；
- 启动后自动打开浏览器，默认地址 `http://127.0.0.1:8765`（端口被占用时自动换空闲端口），接口文档位于 `/docs`。

### 方式二：完整技术栈（Ollama + bge-m3 + Milvus）

1. 安装 Ollama 并拉取模型：

   ```powershell
   ollama pull qwen2.5:1.5b
   ollama pull bge-m3
   ```

2. 启动 Milvus 及其依赖（etcd、MinIO）：

   ```powershell
   docker compose up -d --wait
   ```

3. 复制配置并安装完整依赖：

   ```powershell
   copy .env.example .env
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements-full.txt
   ```

4. 环境自检并启动：

   ```powershell
   python scripts/check_env.py
   python launch.py
   ```

`start.cmd` 会自动创建虚拟环境、检查并安装依赖、启动服务；检测到 `.env` 时会安装 `requirements-full.txt`（含 Milvus / MySQL 客户端）。

### 联网搜索（可选）

1. 在系统中设置环境变量 `FAN-API`，值为 DeepSeek Search API Key；
2. 在 `.env` 中保持 `WEB_SEARCH_ENABLED=true`（默认已开启）。

API Key 只从进程环境变量读取，**不要**写入 `.env`、代码或仓库。未配置 Key 时 `search_web` 工具不可用，其余功能不受影响。

### 配置项

所有配置均可通过环境变量或项目根目录下的 `.env` 覆盖，完整示例见 [`.env.example`](.env.example)。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_MODE` | `ollama` | `ollama` 使用本地模型；`extract` 仅返回检索摘录 |
| `CHAT_MODEL` | `qwen2.5:1.5b` | Ollama 对话模型 |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 服务地址 |
| `EMBED_PROVIDER` | `hash` | `hash` 离线编码；`ollama` 使用 `bge-m3` |
| `EMBED_MODEL` | `bge-m3` | Embedding 模型 |
| `VECTOR_BACKEND` | `local` | `local` SQLite 向量；`milvus` 使用 Milvus |
| `MILVUS_URI` | `http://127.0.0.1:19530` | Milvus 地址 |
| `DATA_DIR` | `./data` | SQLite 与本地向量数据目录 |
| `MIN_SCORE` | 自动 | 检索相似度阈值（hash 模式 0.12，ollama 模式 0.35） |
| `RETRIEVE_TOP_K` / `RERANK_TOP_N` / `CONTEXT_TOP_N` | `12` / `5` / `3` | 检索与重排参数 |
| `API_KEY` | 空 | 设置后所有 `/api/*` 请求需携带 `X-API-Key` 请求头 |
| `WEB_SEARCH_ENABLED` | `true` | 是否启用联网搜索 |
| `WEB_SEARCH_API_KEY_ENV` | `FAN-API` | 存放搜索 Key 的系统环境变量名 |

## 项目结构

```text
.
├── app/                    # 后端应用
│   ├── main.py             # FastAPI 入口、路由、鉴权与异常处理
│   ├── service.py          # 文档入库、会话编排、降级策略
│   ├── agent.py            # ReAct Agent 与工具（知识库 / 联网 / 计算器）
│   ├── rag.py              # 文档加载、语义切分、混合检索与重排
│   ├── storage.py          # SQLAlchemy 元数据、聊天记忆与向量存储
│   ├── embeddings.py       # Ollama bge-m3 / 离线 hash 向量
│   ├── memory.py           # SQL 会话记忆
│   ├── generation.py       # 直接 RAG 生成
│   ├── web_search.py       # DeepSeek Search API 封装
│   ├── prompts.py          # CO-STAR 提示词
│   ├── config.py           # 环境配置
│   ├── schemas.py          # 请求 / 响应模型
│   ├── domain.py           # 领域数据结构
│   ├── errors.py           # 业务异常
│   └── text_utils.py       # 文本处理与追问识别工具
├── web/                    # 前端页面（原生 HTML / CSS / JS）
├── examples/               # 虚构示例制度文档（用于演示导入）
├── scripts/check_env.py    # 环境自检脚本
├── tests/                  # unittest 单元测试与接口测试
├── data/                   # 运行时数据（已 gitignore）
├── launch.py               # 启动入口（自动打开浏览器）
├── start.cmd               # Windows 一键启动脚本
├── docker-compose.yml      # Milvus + etcd + MinIO
├── requirements.txt        # 基础依赖
├── requirements-full.txt   # 完整模式依赖（含 Milvus / MySQL）
└── .env.example            # 配置示例
```

## API 概览

未设置 `API_KEY` 时 `/api/*` 可直接访问；设置后需在请求头中携带 `X-API-Key`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查（无需鉴权） |
| GET | `/api/status` | 服务、模型与存储状态 |
| GET | `/api/documents` | 文档列表 |
| POST | `/api/documents` | 上传文档（multipart，TXT / PDF，默认上限 10 MB） |
| POST | `/api/examples` | 一键导入 `examples/` 中的示例制度 |
| DELETE | `/api/documents/{doc_id}` | 删除文档及其向量 |
| POST | `/api/chat` | 问答（支持 `agent` / `rag` 模式、会话 ID） |
| GET | `/api/sessions/{session_id}/messages` | 会话历史 |
| DELETE | `/api/sessions/{session_id}` | 清空会话 |

启动后可访问 `http://127.0.0.1:8765/docs` 查看交互式接口文档。

## 测试

测试全部离线运行（使用 Fake LLM / Fake Milvus / 临时目录），不依赖 Ollama、Milvus 或网络。在项目根目录执行：

```powershell
.venv\Scripts\python.exe -m unittest tests.test_agent tests.test_api tests.test_rag tests.test_storage_milvus tests.test_web_search -v
```

## 说明

- `examples/` 中的制度文档均为虚构演示数据；
- `.env`、`data/`、`.venv/`、`.idea/` 等已在 `.gitignore` 中排除，请勿提交真实密钥或运行时数据；
- 默认的 `qwen2.5:1.5b` 适合本地演示，生产环境可在 `.env` 中切换更大参数的对话与 Embedding 模型。
