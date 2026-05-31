"""Fixtures for tool tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.storage.bm25_index import BM25Index, PaperRecord
from backend.storage.chroma_store import ChromaStore
from backend.tools import configure_tools, reset_context


@pytest.fixture
def tool_env(tmp_path: Path, tmp_index_db: Path, tmp_chroma_dir: Path):
    workspace = tmp_path / "workspace"
    papers_dir = workspace / "papers"
    papers_dir.mkdir(parents=True)
    chroma = ChromaStore(str(tmp_chroma_dir), "test_tools")
    bm25 = BM25Index(tmp_index_db)
    configure_tools(bm25_index=bm25, chroma_store=chroma, workspace_root=workspace)
    try:
        yield {"workspace": workspace, "papers_dir": papers_dir, "bm25": bm25, "chroma": chroma}
    finally:
        bm25.close()
        reset_context()


def seed_paper(
    env,
    paper_id: str = "paper1",
    filename: str = "Paper One.pdf",
    status: str = "ready",
    sections: tuple[str, ...] = ("abstract", "method", "experiment"),
) -> Path:
    path = env["papers_dir"] / filename
    path.write_text("pdf-ish", encoding="utf-8")
    env["bm25"].insert_paper(
        PaperRecord(
            paper_id=paper_id,
            filename=filename,
            file_path=str(path),
            file_hash=f"hash-{paper_id}",
            size_kb=12,
            upload_time=datetime.now(timezone.utc).isoformat(),
            status=status,
        )
    )
    if status == "ready":
        ids = []
        docs = []
        embs = []
        metas = []
        idx = 0
        for section in sections:
            for local in range(2 if section == "method" else 1):
                cid = f"{paper_id}__{section}__{idx}"
                ids.append(cid)
                docs.append(
                    f"[{filename} > {section}] "
                    + f"{section} content {local} scaled dot-product attention " * 4
                )
                embs.append([float(idx + 1)] * 10)
                metas.append(
                    {
                        "paper_id": paper_id,
                        "section": section,
                        "chunk_index": idx,
                        "page": idx + 1,
                        "chunk_id": cid,
                        "file_path": str(path),
                        "filename": filename,
                    }
                )
                idx += 1
        env["chroma"].add_chunks(ids, docs, embs, metas)
        env["bm25"].add_chunks([(ids[i], paper_id, docs[i]) for i in range(len(ids))])
    return path
