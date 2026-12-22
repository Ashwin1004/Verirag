# VeriRAG Confidence Indicator Rules (`agentic_v2`)

Confidence (`high`, `medium`, or `low`) is computed deterministically in `backend/app/graph/confidence.py` (no LLM calls, zero quota cost) and returned alongside human-readable `confidence_reasons`.

## Inputs
- `final_status` (`answered_docs`, `answered_web`, `answered_direct`, `refused`, `blocked`)
- `source_type` (`documents`, `web`, `direct`, `none`)
- `retry_count` and whether the grader marked context sufficient on the first attempt (`retry_count == 0`)
- Best Cohere rerank relevance score across selected chunks (`rerank_score`)
- Number of valid mapped citations (`len(citations)`)
- `faithfulness_passed` (`True` / `False` / `None`)
- `hardened_mode` (`True` when MEDIUM-risk input guard pattern matched)

## Scoring Rules
1. **Refused / Blocked**: Always returns **`low`**.
2. **Direct Answer (`answered_direct`)**: Always returns **`medium`** (no document or web source verification).
3. **Grounded Answers (`answered_docs` / `answered_web`)** start at score `0`:
   - `+2` if grader succeeded on the first attempt (`retry_count == 0` and `sufficient=True`)
   - `+1` if `source_type == "documents"`
   - `+1` if `best_rerank >= 0.50`
   - `+1` if `len(citations) >= 2` (`-2` if `len(citations) == 0`)
   - `+1` if `faithfulness_passed is True` (`-2` if `False`)
   - `-1` if `hardened_mode` is active
4. **Thresholds**:
   - **`high`**: `score >= 4`, `retry_count == 0`, not `hardened_mode`, `faithfulness_passed is not False`, and `len(citations) >= 1`.
   - **`medium`**: `score >= 1` and `len(citations) >= 1`.
   - **`low`**: everything else.

> Rules are fixed by design prior to any Phase 6 evaluation runs and are never tuned on the `test` split.
