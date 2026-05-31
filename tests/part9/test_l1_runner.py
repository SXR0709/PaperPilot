from __future__ import annotations

from eval.loaders import load_retrieval_cases
from eval.runners.l1_runner import run_l1_eval
from eval.schemas import RetrievedChunk


def test_load_retrieval_cases(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        """
        {
          "cases": [
            {
              "case_id": "c1",
              "query": "attention",
              "expected": [{"chunk_id": "chunk-1"}],
              "top_k": 3,
              "tags": ["smoke"]
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    cases = load_retrieval_cases(path)

    assert cases[0].case_id == "c1"
    assert cases[0].expected[0].chunk_id == "chunk-1"
    assert cases[0].top_k == 3


def test_run_l1_eval_with_fake_search():
    cases = load_retrieval_cases("eval/cases/l1_retrieval/sample.json")

    def fake_search(query, paper_id=None, section=None, top_k=5):
        return [
            RetrievedChunk(
                chunk_id="attention_is_all_you_need__method__0",
                paper_id="attention_is_all_you_need",
                section="method",
                score=1.0,
            )
        ]

    result = run_l1_eval(cases, fake_search)

    assert result.suite == "l1_retrieval"
    assert result.summary["recall@1"] == 1.0
    assert result.cases[0].metrics["hit@1"] == 1.0

