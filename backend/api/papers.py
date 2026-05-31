"""Paper REST endpoints."""

from __future__ import annotations

import asyncio
import shutil
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, UploadFile
from fastapi.responses import Response

from backend.config import MARKER_TIMEOUT_SEC, MAX_PDF_SIZE_MB
from backend.harness.events import PaperIndexedEvent, PaperIndexFailedEvent
from backend.knowledge.file_processor import compute_file_hash, generate_paper_id
from backend.storage.bm25_index import PaperRecord

router = APIRouter(prefix="/papers", tags=["papers"])


@router.post("/upload", status_code=202)
async def upload_paper(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile,
):
    runtime = _runtime(request)
    _require_ready(runtime)

    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise _error(400, "NOT_PDF", "仅支持 PDF 文件")

    content = await file.read()
    max_bytes = MAX_PDF_SIZE_MB * 1024 * 1024
    if len(content) > max_bytes:
        raise _error(413, "PDF_TOO_LARGE", f"PDF 超过 {MAX_PDF_SIZE_MB}MB 限制")

    runtime.papers_dir.mkdir(parents=True, exist_ok=True)
    temp_path = runtime.papers_dir / filename
    temp_path.write_bytes(content)
    file_hash = compute_file_hash(temp_path)
    duplicate_id = runtime.bm25_index.check_hash_exists(file_hash)
    if duplicate_id:
        temp_path.unlink(missing_ok=True)
        raise _error(409, "DUPLICATE", f"该论文已上传：{duplicate_id}")

    existing_ids = {paper.paper_id for paper in runtime.bm25_index.list_papers()}
    paper_id = generate_paper_id(filename, existing_ids)
    stored_path = runtime.papers_dir / f"{paper_id}.pdf"
    if stored_path != temp_path:
        if stored_path.exists():
            stored_path.unlink()
        temp_path.rename(stored_path)

    runtime.bm25_index.insert_paper(
        PaperRecord(
            paper_id=paper_id,
            filename=filename,
            file_path=str(stored_path),
            file_hash=file_hash,
            size_kb=max(1, len(content) // 1024),
            upload_time=datetime.now(timezone.utc).isoformat(),
            status="processing",
        )
    )

    background_tasks.add_task(index_paper_task, runtime, paper_id, stored_path, filename)
    return {"paper_id": paper_id, "filename": filename, "status": "processing"}


@router.get("")
async def list_papers(request: Request, path: str | None = None, sort_by: str = "upload_time_desc"):
    runtime = _runtime(request)
    _require_ready(runtime)
    papers = runtime.bm25_index.list_papers(path=path, sort_by=sort_by)
    return {
        "papers": [
            {
                "paper_id": p.paper_id,
                "filename": p.filename,
                "file_path": p.file_path,
                "upload_time": p.upload_time,
                "size_kb": p.size_kb,
                "status": p.status,
                "fail_reason": p.fail_reason,
                "indexed": p.status == "ready",
            }
            for p in papers
        ]
    }


@router.delete("/{paper_id}")
async def delete_paper(request: Request, paper_id: str):
    runtime = _runtime(request)
    _require_ready(runtime)
    paper = runtime.bm25_index.get_paper(paper_id)
    if paper is None:
        raise _error(404, "PAPER_NOT_FOUND", f"论文 {paper_id} 不存在")
    if paper.status == "processing":
        raise _error(409, "STILL_INDEXING", f"论文 {paper_id} 正在索引中")

    Path(paper.file_path).unlink(missing_ok=True)
    runtime.chroma_store.delete_by_paper_id(paper_id)
    runtime.bm25_index.delete_chunks_by_paper(paper_id)
    runtime.bm25_index.delete_paper(paper_id)
    return {"paper_id": paper_id, "filename": paper.filename, "status": "deleted"}


@router.get("/{paper_id}/preview")
async def preview_paper(request: Request, paper_id: str, page: int = 1):
    runtime = _runtime(request)
    _require_ready(runtime)
    paper = runtime.bm25_index.get_paper(paper_id)
    if paper is None:
        raise _error(404, "PAPER_NOT_FOUND", f"论文 {paper_id} 不存在")
    if page < 1:
        raise _error(400, "INVALID_PAGE", "page 必须从 1 开始")

    fitz = __import__("fitz")
    doc = fitz.open(paper.file_path)
    try:
        if page > doc.page_count:
            raise _error(400, "INVALID_PAGE", f"页码超出范围：1-{doc.page_count}")
        pdf_page = doc.load_page(page - 1)
        pix = pdf_page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        return Response(content=pix.tobytes("png"), media_type="image/png")
    finally:
        doc.close()


async def index_paper_task(runtime, paper_id: str, file_path: Path, filename: str) -> None:
    try:
        await asyncio.wait_for(
            runtime.index_paper(paper_id=paper_id, file_path=file_path, filename=filename),
            timeout=MARKER_TIMEOUT_SEC + 30,
        )
        runtime.bm25_index.update_paper_status(paper_id, "ready")
        await runtime.broadcast(PaperIndexedEvent(paper_id=paper_id, filename=filename))
    except Exception as exc:
        runtime.chroma_store.delete_by_paper_id(paper_id)
        runtime.bm25_index.delete_chunks_by_paper(paper_id)
        runtime.bm25_index.update_paper_status(paper_id, "failed", str(exc))
        await runtime.broadcast(
            PaperIndexFailedEvent(paper_id=paper_id, filename=filename, reason=str(exc))
        )


def _runtime(request: Request):
    return request.app.state.runtime


def _require_ready(runtime) -> None:
    if not runtime.ready:
        raise _error(503, "SERVICE_LOADING", "服务正在启动中")


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"error_code": code, "message": message})
