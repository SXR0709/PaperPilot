"""全局 pytest fixtures。"""

import os
import tempfile
from pathlib import Path

import pytest


def pytest_collection_modifyitems(config, items):
    """Keep heavyweight model acceptance tests opt-in."""
    if os.getenv("RUN_MODEL_ACCEPTANCE") == "1":
        return
    skip_model = pytest.mark.skip(
        reason="set RUN_MODEL_ACCEPTANCE=1 to run heavyweight model acceptance tests"
    )
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip_model)


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """临时 data/ 目录。"""
    papers = tmp_path / "papers"
    papers.mkdir()
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    chroma = tmp_path / "chroma"
    chroma.mkdir()
    return tmp_path


@pytest.fixture
def tmp_index_db(tmp_path: Path) -> Path:
    """临时 index.db 路径。"""
    return tmp_path / "index.db"


@pytest.fixture
def tmp_trace_db(tmp_path: Path) -> Path:
    """临时 trace.db 路径。"""
    return tmp_path / "trace.db"


@pytest.fixture
def tmp_chroma_dir(tmp_path: Path) -> Path:
    """临时 ChromaDB 持久化目录。"""
    d = tmp_path / "chroma"
    d.mkdir()
    return d


@pytest.fixture
def tmp_sessions_dir(tmp_path: Path) -> Path:
    """临时 sessions/ 目录。"""
    d = tmp_path / "sessions"
    d.mkdir()
    return d
