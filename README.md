# PaperPilot

本地论文库智能分析助手。上传 PDF 论文，通过多轮对话完成阅读、分析、对比和文件整理。

基于 Harness 架构自研 Agent 骨架，不依赖 LangChain / LlamaIndex 等框架。

## 功能

- 上传 PDF 论文，自动解析、语义切块、建立向量 + BM25 混合索引
- 多轮对话分析论文，Agent 自主决策调用工具检索和阅读
- 混合 RAG 检索：向量召回 + BM25 关键词召回 + RRF 融合 + Cross-Encoder 精排
- 渐进式阅读：搜索预览 -> 按需展开原文 -> 按章节精读，不一次灌全文
- 文件管理（移动 / 删除 / 写入），危险操作需用户确认（Human-in-the-Loop）
- DeepSeek 思考模式：推理链（reasoning_content）与最终回答天然分离
- 推理过程实时流式展示，工具调用树状可视化
- 多会话管理，切换会话不中断后台运行的任务
- Agent 回答支持 Markdown + LaTeX 公式渲染

## 架构

```
┌─────────────────────────────────────────────────────────────────┐
│  Frontend（React + TypeScript + Vite）                           │
│  论文列表 │ 对话区（轮次分组 + 流式思考 + 工具树）│ PDF 预览     │
└────────────────────────┬────────────────────────────────────────┘
                         │ WebSocket（实时事件流）/ REST API
┌────────────────────────▼────────────────────────────────────────┐
│  Backend（FastAPI + asyncio）                                    │
│                                                                  │
│  ┌─ Harness 骨架 ──────────────────────────────────────────────┐ │
│  │                                                              │ │
│  │  Agent Loop ─── ReAct 循环，最多 20 步                       │ │
│  │      │          每步：组装上下文 → LLM 推理 → 执行工具 → 循环 │ │
│  │      │                                                       │ │
│  │      ├── Context Manager                                     │ │
│  │      │     上下文组装 + 历史硬压缩（轮次边界对齐）            │ │
│  │      │     + KV-cache 友好排列 + 孤立 tool 消息清理          │ │
│  │      │                                                       │ │
│  │      ├── LLM Adapter                                         │ │
│  │      │     DeepSeek V4 Flash，reasoning_content 思考模式      │ │
│  │      │     流式拼接 tool call，指数退避重试                   │ │
│  │      │                                                       │ │
│  │      ├── Scheduler                                           │ │
│  │      │     depends_on 拓扑排序 → 批内并行批间串行             │ │
│  │      │     循环依赖 DFS 检测，父节点缺失降级处理             │ │
│  │      │                                                       │ │
│  │      ├── Tool Runtime                                        │ │
│  │      │     Pydantic 自动生成 JSON Schema + 入参校验           │ │
│  │      │     ToolError → error_code + hint 引导 LLM 自愈       │ │
│  │      │                                                       │ │
│  │      ├── Hook Registry（4 个横切点）                          │ │
│  │      │     pre/post_llm_call：预算检查 / 循环检测 / 敏感过滤  │ │
│  │      │     pre/post_tool_call：HIL 确认 / Trace / 结果过滤    │ │
│  │      │                                                       │ │
│  │      └── Session                                             │ │
│  │            断开 WebSocket 不中断任务，重连时复用运行中 Session │ │
│  │            asyncio.Queue 实现 HIL 挂起 / 恢复                │ │
│  └──────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  ┌─ 知识库层 ───────────────┐  ┌─ 工具集（9 个）──────────────┐  │
│  │  PDF 解析 (MarkItDown)   │  │  list_papers / search_papers │  │
│  │  语义切块 (header+滑窗)  │  │  read_chunks / read_paper    │  │
│  │  Embedding (DashScope)   │  │  write_file / delete_file    │  │
│  │  BM25 (jieba+rank_bm25)  │  │  move_file / create_folder   │  │
│  │  RAG 管道 (RRF+Reranker) │  │  ask_user                    │  │
│  └──────────────────────────┘  └──────────────────────────────┘  │
│                                                                  │
│  ┌─ 存储层 ────────────────────────────────────────────────────┐ │
│  │  ChromaDB（向量）│ SQLite（BM25 / Trace）│ JSONL（会话历史） │ │
│  └──────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

## 设计重点

### ReAct 循环

论文分析是探索性任务（不知道答案在哪篇论文、哪个章节），无法提前规划全部步骤。采用 ReAct：每步 LLM 推理后决定调用什么工具，工具结果反馈后继续推理，直到给出最终回答或达到步数上限。

### 两步检索（search -> read_chunks）

`search_papers` 只返回候选清单（chunk_id + preview 预览），不返回完整原文。LLM 根据 preview 和 score 判断哪些值得展开，再用 `read_chunks` 按需取回原文。好处：messages 里不堆大块文本，历史压缩逻辑简化，上下文利用率高。

### 混合 RAG

```
Query → 向量召回 Top-20（ChromaDB HNSW）
      → BM25 召回 Top-20（jieba 分词）
      → RRF 融合（k=60，只看排名不看分数，天然解决量纲问题）
      → Reranker 精排（Cross-Encoder，query+chunk 逐对打分）→ Top-K
```

向量懂语义，BM25 精确匹配专有名词（BERT、公式符号），两路互补。

### 上下文压缩

参考 Claude Code 的 compaction 机制，直接用摘要替换 messages 中的旧消息（硬压缩）。压缩切割点对齐到 user 消息边界，保证 `assistant(tool_calls) → tool` 序列不被拆散。额外兜底：发送给 LLM 前过滤孤立的 tool 消息，防止 API 格式错误。

### Hook 横切

Safety（HIL 确认、敏感过滤、预算检查）和 Observability（Trace、Token 统计）通过 4 个 Hook 点透明挂载，业务代码不感知。新增检查只需 `hooks.register("pre_tool_call", fn)`，不改 Agent Loop 一行代码。

### 工具调度

LLM 在每个工具的 `depends_on` 字段声明依赖关系。Scheduler 做拓扑排序，无依赖的工具并行执行，有依赖的等待前置完成。循环依赖 DFS 检测，父节点不存在时降级为无依赖。

### 断开重连

用户切换会话时前端断开 WebSocket，但后端不取消正在运行的 Agent 任务。`send_event` 静默丢弃无连接的事件，消息照常写入 JSONL。用户切回时，新 WebSocket 挂回原 Session，发送 `session_history` 恢复前端状态。

## 技术栈

| 组件 | 技术 |
|------|------|
| 主推理 LLM | DeepSeek V4 Flash（OpenAI 兼容 API，思考模式） |
| 辅助 LLM | Qwen2.5-7B-Instruct（问题改写 / 历史压缩 / 会话命名） |
| Embedding | DashScope text-embedding-v4 / 可选本地 BGE-M3 |
| Reranker | DashScope qwen3-rerank / 可选本地 BGE-Reranker-v2-m3 |
| 向量数据库 | ChromaDB（本地持久化） |
| 关键词检索 | rank_bm25 + jieba + SQLite |
| PDF 解析 | MarkItDown -> PyMuPDF 兜底 |
| 后端 | FastAPI + Uvicorn + asyncio |
| 前端 | React 18 + TypeScript + Vite |
| 公式渲染 | react-markdown + remark-math + rehype-katex |

## 快速开始

### 环境要求

- Python 3.11+
- Node.js 18+
- [uv](https://docs.astral.sh/uv/)（Python 包管理）

### 配置

复制 `.env.example` 为 `.env`，填入 API Key：

```env
DEEPSEEK_API_KEY=sk-...          # 必填，主推理模型
QWEN_API_KEY=sk-...              # 可选，问题改写 / 历史压缩
DASHSCOPE_API_KEY=sk-...         # 可选，Embedding / Rerank
```

主要环境变量：

| 变量 | 必填 | 说明 |
|------|------|------|
| `DEEPSEEK_API_KEY` | 是 | DeepSeek 主推理模型 |
| `QWEN_API_KEY` | 否 | 问题改写 / 历史压缩 / 会话命名 |
| `DASHSCOPE_API_KEY` | 否 | Embedding / Rerank，未设置时复用 QWEN_API_KEY |
| `EMBEDDING_PROVIDER` | 否 | `dashscope`(默认) / `local_bge` |
| `RERANKER_PROVIDER` | 否 | `dashscope`(默认) / `local_bge` |
| `PAPER_AGENT_PDF_PARSER` | 否 | `markitdown`(默认) / `pymupdf` / `marker` |

完整变量列表见 `.env.example`。

### 启动后端

```bash
uv sync                    # 安装依赖（首次）
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

`http://127.0.0.1:8000/health` 返回 `{"status":"ready"}` 即就绪。

### 启动前端

```bash
cd frontend
npm install                # 首次
npm run dev
```

浏览器访问 `http://127.0.0.1:5173`。

### 运行测试

```bash
uv run pytest tests/ -v
```

## 项目结构

```
PaperPilot/
├── backend/
│   ├── main.py                     # FastAPI 入口，启动序列
│   ├── config.py                   # 全局配置常量
│   ├── api/
│   │   ├── chat.py                 # WebSocket 对话端点，会话管理
│   │   └── papers.py               # 论文上传 / 删除 / 列表 / 预览
│   ├── harness/                    # Agent 骨架（核心）
│   │   ├── agent_loop.py           #   ReAct 循环 + 异常兜底
│   │   ├── context_manager.py      #   上下文组装 + 硬压缩 + 轮次对齐
│   │   ├── llm_adapter.py          #   DeepSeek Adapter（reasoning 模式）
│   │   ├── scheduler.py            #   depends_on 拓扑排序 + 批次执行
│   │   ├── tool_runtime.py         #   工具注册 / Pydantic 校验 / 执行
│   │   ├── hooks.py                #   Hook 注册表 + HookTerminateError
│   │   ├── session.py              #   Session 生命周期（断开重连）
│   │   ├── events.py               #   WebSocket 事件定义
│   │   ├── models.py               #   Message / ToolCall / ChatChunk
│   │   └── memory_state.py         #   JSONL 持久化 + 会话命名
│   ├── hooks_impl/                 # Hook 具体实现
│   │   ├── hil.py                  #   HIL 人在回路确认
│   │   ├── trace.py                #   LLM / 工具调用 Trace
│   │   ├── budget.py               #   Token 预算检查
│   │   ├── loop_detector.py        #   循环调用检测 + reflection 注入
│   │   └── filters.py              #   敏感信息过滤 + Token 统计
│   ├── tools/                      # 9 个工具
│   │   ├── search_papers.py        #   混合检索 → 候选清单 + preview
│   │   ├── read_chunks.py          #   按 chunk_id 取完整原文
│   │   ├── read_paper.py           #   按章节 / 全文读取（支持分页）
│   │   ├── list_papers.py          #   列出论文元数据
│   │   ├── ask_user.py             #   主动询问用户
│   │   ├── write_file.py           #   写入文件（HIL）
│   │   ├── delete_file.py          #   删除文件 + 清理索引（HIL）
│   │   ├── move_file.py            #   移动文件（HIL）
│   │   └── create_folder.py        #   创建文件夹（HIL）
│   ├── knowledge/                  # 知识库 / RAG 管道
│   │   ├── rag_pipeline.py         #   向量 + BM25 双路召回 + RRF + Reranker
│   │   ├── file_processor.py       #   上传处理流程编排
│   │   ├── chunker.py              #   语义切块（header + 滑窗）
│   │   ├── embedder.py             #   Embedding / Rerank Provider
│   │   ├── marker_parser.py        #   PDF → Markdown 解析
│   │   └── section_normalizer.py   #   章节名标准化
│   ├── llm/                        # LLM 策略
│   │   ├── system_prompt.py        #   System Prompt 模块化组装
│   │   ├── query_rewriter.py       #   Qwen 问题改写
│   │   └── qwen_client.py          #   Qwen API 客户端
│   └── storage/                    # 存储访问
│       ├── chroma_store.py         #   ChromaDB 向量读写
│       ├── bm25_index.py           #   BM25 内存索引 + SQLite 持久化
│       ├── session_store.py        #   会话 JSONL + index.json
│       └── trace_db.py             #   Trace SQLite
│
├── frontend/
│   └── src/
│       ├── App.tsx                 # 全局状态 + WebSocket 事件分发
│       ├── components/
│       │   ├── ChatPanel.tsx       #   轮次分组渲染 + Markdown / LaTeX
│       │   ├── ThinkingBubble.tsx  #   推理链流式展示（可折叠）
│       │   ├── ToolCallTree.tsx    #   工具调用树状展示
│       │   ├── HILDialog.tsx       #   人在回路确认框
│       │   ├── PaperList.tsx       #   论文库面板
│       │   ├── PdfPreview.tsx      #   PDF 页面预览
│       │   ├── SessionList.tsx     #   会话列表
│       │   └── AskUserInput.tsx    #   Agent 提问输入框
│       ├── hooks/
│       │   └── useWebSocket.ts     #   WebSocket 连接管理（竞态保护）
│       └── api/
│           └── client.ts           #   REST API 封装
│
├── tests/                          # 分层测试（part1 ~ part9）
├── eval/                           # 评测框架
├── .env.example                    # 环境变量模板
└── pyproject.toml                  # Python 依赖
```
