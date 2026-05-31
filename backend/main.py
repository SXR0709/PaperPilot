"""FastAPI entrypoint."""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request

from backend.api import chat, papers
from backend.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    DASHSCOPE_API_KEY,
    DATA_DIR,
    EMBEDDING_PROVIDER,
    ENABLE_VECTOR_INDEX,
    INDEX_DB_PATH,
    PAPERS_DIR,
    RERANKER_PROVIDER,
    SESSIONS_DIR,
    TRACE_DB_PATH,
)
from backend.harness.agent_loop import AgentLoop
from backend.harness.context_manager import ContextManager
from backend.harness.hooks import HookRegistry
from backend.harness.llm_adapter import DeepSeekAdapter
from backend.harness.memory_state import MemoryState
from backend.harness.scheduler import Scheduler
from backend.hooks_impl import register_all_hooks
from backend.knowledge.embedder import (
    DashScopeEmbedder,
    DashScopeReranker,
)
from backend.knowledge.file_processor import process_paper
from backend.knowledge.rag_pipeline import RAGPipeline
from backend.llm.qwen_client import QwenClient
from backend.llm.query_rewriter import rewrite_query
from backend.storage.bm25_index import BM25Index
from backend.storage.chroma_store import ChromaStore
from backend.storage.session_store import SessionStore
from backend.storage.trace_db import TraceDB
from backend.tools import configure_tools, register_all_tools


@dataclass
class AppRuntime:
    ready: bool = False
    status: str = "loading"
    started_at: float = field(default_factory=time.time)
    models_loaded: list[str] = field(default_factory=list)
    data_dir: Path = DATA_DIR
    papers_dir: Path = PAPERS_DIR
    sessions_dir: Path = SESSIONS_DIR
    bm25_index: Any | None = None
    chroma_store: Any | None = None
    trace_db: Any | None = None
    session_store: Any | None = None
    embedder: Any | None = None
    reranker: Any | None = None
    rag_pipeline: Any | None = None
    agent_loop: Any | None = None
    active_sessions: dict[str, Any] = field(default_factory=dict)
    loop_tasks: dict[str, asyncio.Task] = field(default_factory=dict)
    index_paper: Callable[..., Any] | None = None

    async def broadcast(self, event) -> None:
        for session in list(self.active_sessions.values()):
            await session.send_event(event)


def create_app(testing: bool = False, runtime: AppRuntime | None = None) -> FastAPI:
    lifespan = _testing_lifespan(runtime) if testing else _lifespan
    app = FastAPI(title="Paper Agent", lifespan=lifespan)
    app.include_router(papers.router)
    app.include_router(chat.router)

    @app.get("/health")
    async def health(request: Request):
        rt: AppRuntime = request.app.state.runtime
        return {
            "status": rt.status,
            "models_loaded": rt.models_loaded,
            "uptime_seconds": int(time.time() - rt.started_at),
        }

    return app


def _testing_lifespan(runtime: AppRuntime | None):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime or AppRuntime(ready=True, status="ready")
        yield
        await _shutdown_runtime(app.state.runtime)

    return lifespan


@asynccontextmanager
async def _lifespan(app: FastAPI):
    runtime = AppRuntime()
    app.state.runtime = runtime
    try:
        _load_dotenv()
        await _startup_runtime(runtime)
        yield
    finally:
        await _shutdown_runtime(runtime)


async def _startup_runtime(runtime: AppRuntime) -> None:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required")

    for directory in [runtime.data_dir, runtime.papers_dir, runtime.sessions_dir, CHROMA_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    runtime.chroma_store = ChromaStore(str(CHROMA_DIR), CHROMA_COLLECTION_NAME)
    runtime.bm25_index = BM25Index(INDEX_DB_PATH)
    runtime.bm25_index.rebuild_memory_index()
    runtime.trace_db = TraceDB(TRACE_DB_PATH)
    runtime.session_store = SessionStore(runtime.sessions_dir)

    skip_models = os.getenv("PAPER_AGENT_SKIP_MODEL_LOAD") == "1"
    if not skip_models:
        load_tasks = [_load_reranker()]
        if ENABLE_VECTOR_INDEX:
            load_tasks.insert(0, _load_embedder())
            runtime.embedder, runtime.reranker = await asyncio.gather(*load_tasks)
            runtime.models_loaded.extend(
                [f"embedding:{EMBEDDING_PROVIDER}", f"reranker:{RERANKER_PROVIDER}"]
            )
        else:
            (runtime.reranker,) = await asyncio.gather(*load_tasks)
            runtime.models_loaded.extend([f"reranker:{RERANKER_PROVIDER}", "vector_index_disabled"])

    runtime.rag_pipeline = RAGPipeline(
        runtime.chroma_store,
        runtime.bm25_index,
        runtime.embedder,
        runtime.reranker,
    )

    qwen_key = os.getenv("QWEN_API_KEY", "")
    qwen = QwenClient(api_key=qwen_key) if qwen_key else None
    llm = DeepSeekAdapter(api_key=api_key)
    hooks = HookRegistry()
    register_all_hooks(hooks, trace_db=runtime.trace_db)
    memory = MemoryState(runtime.session_store, qwen_client=qwen)
    runtime.agent_loop = AgentLoop(
        llm=llm,
        context_manager=ContextManager(qwen_client=qwen),
        scheduler=Scheduler(),
        hooks=hooks,
        memory_state=memory,
        papers_provider=lambda: runtime.bm25_index.list_papers(),
        query_rewriter=(
            lambda question, history, papers, paper_refs=None: rewrite_query(
                question, history, papers, qwen, focus_papers=paper_refs
            )
            if qwen
            else _identity_rewrite(question)
        ),
    )

    configure_tools(
        bm25_index=runtime.bm25_index,
        chroma_store=runtime.chroma_store,
        rag_pipeline=runtime.rag_pipeline,
        workspace_root=Path(".").resolve(),
    )
    register_all_tools()

    async def real_index_paper(paper_id: str, file_path: Path, filename: str):
        if ENABLE_VECTOR_INDEX and runtime.embedder is None:
            raise RuntimeError("Embedding model is not loaded")
        return await asyncio.to_thread(
            process_paper,
            file_path,
            paper_id,
            Path(filename).stem,
            runtime.chroma_store,
            runtime.bm25_index,
            runtime.embedder,
        )

    runtime.index_paper = real_index_paper
    runtime.ready = True
    runtime.status = "ready"


async def _load_embedder():
    return DashScopeEmbedder(api_key=DASHSCOPE_API_KEY)


async def _load_reranker():
    return DashScopeReranker(api_key=DASHSCOPE_API_KEY)


async def _identity_rewrite(question: str) -> str:
    return question


async def _shutdown_runtime(runtime: AppRuntime) -> None:
    for task in list(runtime.loop_tasks.values()):
        task.cancel()
    if runtime.bm25_index:
        runtime.bm25_index.close()
    if runtime.trace_db:
        runtime.trace_db.close()


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


app = create_app()
