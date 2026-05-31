"""全局配置常量。设计文档 §10.2。"""

import os
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


_load_dotenv()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()

# ── 模型 ──────────────────────────────────────────────────────
DEEPSEEK_MODEL = "deepseek-v4-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
QWEN_MODEL = "qwen2.5-7b-instruct"
QWEN_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DASHSCOPE_API_KEY = _env_str("QWEN_API_KEY", "") or _env_str("DASHSCOPE_API_KEY", "")
DASHSCOPE_API_BASE = _env_str("DASHSCOPE_API_BASE", "https://dashscope.aliyuncs.com/api/v1")
BGE_M3_MODEL_PATH = "./models/bge-m3"
BGE_RERANKER_PATH = "./models/bge-reranker-v2-m3"
BGE_EMBEDDING_DIM = 1024
EMBEDDING_PROVIDER = "dashscope"
RERANKER_PROVIDER = "dashscope"
ENABLE_VECTOR_INDEX = os.getenv("PAPER_AGENT_VECTOR_INDEX", "1") != "0"
BGE_EMBED_BATCH_SIZE = _env_int("BGE_EMBED_BATCH_SIZE", 8)
BGE_EMBED_MAX_LENGTH = _env_int("BGE_EMBED_MAX_LENGTH", 512)
BGE_QUERY_MAX_LENGTH = _env_int("BGE_QUERY_MAX_LENGTH", 512)
DASHSCOPE_EMBEDDING_MODEL = _env_str("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4")
DASHSCOPE_EMBEDDING_DIMENSIONS = _env_int("DASHSCOPE_EMBEDDING_DIMENSIONS", 1024)
DASHSCOPE_EMBED_BATCH_SIZE = _env_int("DASHSCOPE_EMBED_BATCH_SIZE", 10)
DASHSCOPE_RERANK_MODEL = _env_str("DASHSCOPE_RERANK_MODEL", "qwen3-rerank")

# ── Token 预算 ────────────────────────────────────────────────
CONTEXT_WINDOW = 64_000
SYSTEM_PROMPT_TOKENS = 2_000
TOOL_SCHEMAS_TOKENS = 3_000
LLM_OUTPUT_RESERVE = 2_000
HISTORY_BUDGET = (
    CONTEXT_WINDOW - SYSTEM_PROMPT_TOKENS - TOOL_SCHEMAS_TOKENS - LLM_OUTPUT_RESERVE
)  # 57000
COMPRESSION_THRESHOLD = 0.70

# ── Agent ─────────────────────────────────────────────────────
MAX_STEPS = 20
LOOP_DETECT_WINDOW = 3

# ── RAG ───────────────────────────────────────────────────────
CHUNK_MAX_TOKENS = 800
CHUNK_MIN_TOKENS = 50
CHUNK_OVERLAP_TOKENS = 100
BM25_RECALL_TOP_K = 20
VECTOR_RECALL_TOP_K = 20
DEFAULT_RERANKER_TOP_K = 5
MAX_RERANKER_TOP_K = 20
RRF_K = 60
SEARCH_PREVIEW_CHARS = 100

# ── Query Rewriter ────────────────────────────────────────────
REWRITE_HISTORY_TURNS = 5

# ── 文件上传 ──────────────────────────────────────────────────
MAX_PDF_SIZE_MB = 50
MARKER_TIMEOUT_SEC = 120

# ── 路径 ──────────────────────────────────────────────────────
DATA_DIR = Path("./data")
PAPERS_DIR = DATA_DIR / "papers"
SESSIONS_DIR = DATA_DIR / "sessions"
CHROMA_DIR = DATA_DIR / "chroma"
INDEX_DB_PATH = DATA_DIR / "index.db"
TRACE_DB_PATH = DATA_DIR / "trace.db"

# ── ChromaDB ──────────────────────────────────────────────────
CHROMA_COLLECTION_NAME = "papers"
