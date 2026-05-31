from __future__ import annotations

from eval.graders.retrieval_metrics import grade_retrieval
from eval.schemas import ExpectedChunk, RetrievedChunk


def test_grade_retrieval_scores_hit_and_rank():
    retrieved = [
        RetrievedChunk(chunk_id="c_wrong", paper_id="p2", section="intro", score=0.9),
        RetrievedChunk(chunk_id="c_good", paper_id="p1", section="method", score=0.8),
    ]
    expected = [ExpectedChunk(chunk_id="c_good")]

    metrics = grade_retrieval(retrieved, expected, k_values=(1, 2))

    assert metrics["hit@1"] == 0.0
    assert metrics["hit@2"] == 1.0
    assert metrics["recall@2"] == 1.0
    assert metrics["mrr"] == 0.5


def test_grade_retrieval_matches_paper_and_section_without_chunk_id():
    retrieved = [
        RetrievedChunk(chunk_id="p1__method__0", paper_id="p1", section="method"),
    ]
    expected = [ExpectedChunk(paper_id="p1", section="method")]

    metrics = grade_retrieval(retrieved, expected, k_values=(1,))

    assert metrics["recall@1"] == 1.0
    assert metrics["precision@1"] == 1.0

