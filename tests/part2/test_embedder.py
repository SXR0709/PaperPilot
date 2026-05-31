"""Model-level tests for BGE-M3 and BGE-Reranker."""

from __future__ import annotations

import math
import sys
import types
import json
from pathlib import Path

import pytest

from backend.config import BGE_M3_MODEL_PATH, BGE_RERANKER_PATH
import backend.knowledge.embedder as embedder_module
from backend.knowledge.embedder import (
    DashScopeEmbedder,
    DashScopeReranker,
    Embedder,
    Reranker,
)


def _require_model_path(path: str | Path, name: str) -> Path:
    model_path = Path(path)
    if not model_path.exists():
        pytest.skip(f"{name} not found at {model_path}")
    return model_path


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def test_embedder_passes_batch_size_and_max_length(monkeypatch):
    calls = []

    class FakeBGEM3FlagModel:
        def __init__(self, model_path, use_fp16=True):
            self.model_path = model_path
            self.use_fp16 = use_fp16

        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return {"dense_vecs": [[0.1] * 1024 for _ in texts]}

    fake_module = types.SimpleNamespace(BGEM3FlagModel=FakeBGEM3FlagModel)
    monkeypatch.setitem(sys.modules, "FlagEmbedding", fake_module)
    monkeypatch.setattr(embedder_module, "BGE_EMBED_BATCH_SIZE", 3)
    monkeypatch.setattr(embedder_module, "BGE_EMBED_MAX_LENGTH", 256)
    monkeypatch.setattr(embedder_module, "BGE_QUERY_MAX_LENGTH", 128)

    embedder = Embedder("fake-model")

    vectors = embedder.embed(["a", "b"])
    query_vector = embedder.embed_query("q")

    assert len(vectors) == 2
    assert len(query_vector) == 1024
    assert calls[0][1]["batch_size"] == 3
    assert calls[0][1]["max_length"] == 256
    assert calls[1][1]["batch_size"] == 1
    assert calls[1][1]["max_length"] == 128


def test_dashscope_embedder_batches_and_uses_dimensions():
    calls = []

    class FakeItem:
        def __init__(self, index: int, embedding: list[float]):
            self.index = index
            self.embedding = embedding

    class FakeEmbeddings:
        def create(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                data=[
                    FakeItem(i, [float(i)] * 1024)
                    for i, _text in enumerate(kwargs["input"])
                ]
            )

    fake_client = types.SimpleNamespace(embeddings=FakeEmbeddings())
    embedder = DashScopeEmbedder(
        api_key="key",
        client=fake_client,
        dimensions=1024,
        batch_size=2,
    )

    vectors = embedder.embed(["a", "b", "c"])

    assert len(vectors) == 3
    assert len(calls) == 2
    assert calls[0]["model"] == "text-embedding-v4"
    assert calls[0]["dimensions"] == 1024
    assert calls[0]["input"] == ["a", "b"]
    assert calls[1]["input"] == ["c"]


def test_dashscope_reranker_parses_response():
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(
                {
                    "output": {
                        "results": [
                            {"index": 1, "relevance_score": 0.9},
                            {"index": 0, "relevance_score": 0.4},
                        ]
                    }
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["auth"] = req.headers["Authorization"]
        captured["timeout"] = timeout
        return FakeResponse()

    reranker = DashScopeReranker(
        api_key="key",
        base_api_url="https://dashscope.aliyuncs.com/api/v1",
        urlopen=fake_urlopen,
    )

    results = reranker.rerank("query", ["doc a", "doc b"], top_k=2)

    assert results == [(1, 0.9), (0, 0.4)]
    assert captured["url"].endswith("/services/rerank/text-rerank/text-rerank")
    assert captured["auth"] == "Bearer key"
    assert captured["body"]["model"] == "qwen3-rerank"
    assert captured["body"]["input"]["documents"] == ["doc a", "doc b"]
    assert captured["body"]["parameters"]["top_n"] == 2


@pytest.mark.model
def test_bge_m3_embeddings_are_dense_and_semantic():
    embedder = Embedder(_require_model_path(BGE_M3_MODEL_PATH, "BGE-M3"))

    vectors = embedder.embed(
        [
            "scaled dot-product attention in transformer models",
            "multi-head self attention for sequence modeling",
            "a recipe for banana bread with cinnamon",
        ]
    )

    assert len(vectors) == 3
    assert all(len(v) == 1024 for v in vectors)
    assert all(any(abs(x) > 1e-8 for x in v) for v in vectors)
    assert _cosine(vectors[0], vectors[1]) > _cosine(vectors[0], vectors[2])


@pytest.mark.model
def test_bge_reranker_ranks_relevant_passage_first():
    reranker = Reranker(_require_model_path(BGE_RERANKER_PATH, "BGE-Reranker"))

    results = reranker.rerank(
        "How is scaled dot-product attention computed?",
        [
            "Scaled dot-product attention computes a softmax over query-key dot products.",
            "Banana bread is often baked with cinnamon and walnuts.",
        ],
        top_k=2,
    )

    assert results[0][0] == 0
    assert results[0][1] > results[1][1]
