# Part 9 Eval System

This directory is a sidecar evaluation system. It does not modify the agent
runtime path.

## Layout

- `corpus/`: evaluation PDFs and golden chunk metadata.
- `cases/l1_retrieval/`: retrieval cases with query and expected chunks.
- `cases/l2_l3_harness/`: future multi-step harness and end-to-end cases.
- `graders/`: retrieval metrics, trace checks, and optional LLM judge helpers.
- `runners/`: executable runners for L1/L2/L3.
- `baselines/`: JSON reports used for regression comparison.

## L1 Retrieval Eval

Run against the current local index:

```powershell
uv run python -m eval.runners.l1_runner `
  --cases eval/cases/l1_retrieval/sample.json `
  --out eval/baselines/l1_latest.json
```

The sample case is only a template. Replace it with cases whose `paper_id`,
`section`, or `chunk_id` exist in the indexed eval corpus.

## Case Format

```json
{
  "case_id": "attention_method",
  "query": "scaled dot-product attention",
  "top_k": 5,
  "expected": [
    {"chunk_id": "attention_is_all_you_need__method__0", "weight": 1.0}
  ],
  "tags": ["retrieval", "method"]
}
```

Expected chunks can be exact `chunk_id` matches, or looser
`paper_id + section` matches while the corpus is still being finalized.

