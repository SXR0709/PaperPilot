"""Fixtures for API tests."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.harness.events import FinalAnswerEvent, ThinkingEvent, TerminatedEvent
from backend.main import AppRuntime, create_app
from backend.storage.bm25_index import BM25Index, PaperRecord
from backend.storage.chroma_store import ChromaStore
from backend.storage.session_store import SessionStore
from backend.storage.trace_db import TraceDB
from backend.tools import configure_tools, reset_context


class FakeAgentLoop:
    async def run(self, session, content: str) -> None:
        if content == "slow":
            await asyncio.sleep(1)
        await session.send_event(ThinkingEvent(content=f"thinking:{content}"))
        await session.send_event(FinalAnswerEvent(content=f"answer:{content}"))


@pytest.fixture
def api_runtime(tmp_path: Path):
    data = tmp_path / "data"
    papers = data / "papers"
    sessions = data / "sessions"
    chroma_dir = data / "chroma"
    for path in [papers, sessions, chroma_dir]:
        path.mkdir(parents=True)

    bm25 = BM25Index(data / "index.db")
    chroma = ChromaStore(str(chroma_dir), "test_api")
    trace = TraceDB(data / "trace.db")
    session_store = SessionStore(sessions)
    runtime = AppRuntime(
        ready=True,
        status="ready",
        data_dir=data,
        papers_dir=papers,
        sessions_dir=sessions,
        bm25_index=bm25,
        chroma_store=chroma,
        trace_db=trace,
        session_store=session_store,
        agent_loop=FakeAgentLoop(),
        models_loaded=["fake"],
    )

    async def fake_index_paper(paper_id: str, file_path: Path, filename: str):
        return []

    runtime.index_paper = fake_index_paper
    configure_tools(bm25_index=bm25, chroma_store=chroma, workspace_root=tmp_path)
    try:
        yield runtime
    finally:
        bm25.close()
        trace.close()
        reset_context()


@pytest.fixture
def client(api_runtime):
    app = create_app(testing=True, runtime=api_runtime)
    with TestClient(app) as c:
        yield c


def write_tiny_pdf(path: Path, text: str = "Tiny PDF") -> None:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def pdf_bytes(text: str = "Tiny PDF") -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def seed_paper(runtime, paper_id: str = "p1", status: str = "ready") -> Path:
    path = runtime.papers_dir / f"{paper_id}.pdf"
    write_tiny_pdf(path, text=paper_id)
    runtime.bm25_index.insert_paper(
        PaperRecord(
            paper_id=paper_id,
            filename=f"{paper_id}.pdf",
            file_path=str(path),
            file_hash=f"hash-{paper_id}",
            size_kb=1,
            upload_time=datetime.now(timezone.utc).isoformat(),
            status=status,
        )
    )
    if status == "ready":
        ids = [f"{paper_id}__abstract__0"]
        docs = [f"[{paper_id}.pdf > abstract] scaled dot-product attention"]
        metas = [
            {
                "paper_id": paper_id,
                "section": "abstract",
                "chunk_index": 0,
                "page": 1,
                "chunk_id": ids[0],
            }
        ]
        runtime.chroma_store.add_chunks(ids, docs, [[0.1] * 10], metas)
        runtime.bm25_index.add_chunks([(ids[0], paper_id, docs[0])])
    return path
