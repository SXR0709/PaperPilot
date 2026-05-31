"""L1 retrieval eval runner."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Protocol

from eval.graders.retrieval_metrics import grade_retrieval, summarize_metric_dicts
from eval.loaders import load_retrieval_cases
from eval.report import write_json_report
from eval.schemas import EvalRunResult, RetrievalCase, RetrievalCaseResult, RetrievedChunk


class SearchFn(Protocol):
    def __call__(
        self,
        query: str,
        paper_id: str | None = None,
        section: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


def run_l1_eval(
    cases: list[RetrievalCase],
    search_fn: SearchFn,
    suite: str = "l1_retrieval",
) -> EvalRunResult:
    results: list[RetrievalCaseResult] = []
    for case in cases:
        retrieved = search_fn(
            case.query,
            paper_id=case.paper_id,
            section=case.section,
            top_k=case.top_k,
        )
        metrics = grade_retrieval(retrieved, case.expected)
        results.append(
            RetrievalCaseResult(
                case_id=case.case_id,
                query=case.query,
                retrieved=retrieved,
                expected=case.expected,
                metrics=metrics,
            )
        )
    return EvalRunResult(
        suite=suite,
        cases=results,
        summary=summarize_metric_dicts([case.metrics for case in results]),
    )


def backend_search_fn() -> SearchFn:
    from backend.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, DASHSCOPE_API_KEY, INDEX_DB_PATH
    from backend.knowledge.embedder import DashScopeEmbedder, DashScopeReranker
    from backend.knowledge.rag_pipeline import RAGPipeline
    from backend.storage.bm25_index import BM25Index
    from backend.storage.chroma_store import ChromaStore

    chroma = ChromaStore(str(CHROMA_DIR), CHROMA_COLLECTION_NAME)
    bm25 = BM25Index(INDEX_DB_PATH)
    bm25.rebuild_memory_index()
    pipeline = RAGPipeline(
        chroma,
        bm25,
        DashScopeEmbedder(api_key=DASHSCOPE_API_KEY),
        DashScopeReranker(api_key=DASHSCOPE_API_KEY),
    )

    def search(
        query: str,
        paper_id: str | None = None,
        section: str | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        rows = pipeline.search(query=query, paper_id=paper_id, section=section, top_k=top_k)
        return [
            RetrievedChunk(
                chunk_id=row.chunk_id,
                paper_id=row.paper_id,
                section=row.section,
                score=row.score,
                metadata={"page": row.page},
            )
            for row in rows
        ]

    return search


def main() -> None:
    parser = argparse.ArgumentParser(description="Run L1 retrieval evals.")
    parser.add_argument("--cases", default="eval/cases/l1_retrieval/sample.json")
    parser.add_argument("--out", default="eval/baselines/l1_latest.json")
    args = parser.parse_args()

    cases = load_retrieval_cases(args.cases)
    result = run_l1_eval(cases, backend_search_fn())
    write_json_report(result, args.out)
    print(f"wrote {args.out}")
    print(result.summary)


if __name__ == "__main__":
    main()
