# Model Card — VeriRAG Distilled Grader (Phase G1, Post-Hoc)

- **Model Type**: Binary sequence classifier (`distilbert-base-uncased` fine-tuned) predicting whether a retrieved passage provides sufficient evidence for a question (`GRADER_BACKEND=distilled`).
- **Intended Role**: Local, zero-quota replacement for the LLM `grader` node in the post-hoc `"agentic_distilled"` variant (`DISTILLED_GRADER_THRESHOLD=0.50`, configurable).
- **Training Data & Leakage Controls**:
  - Built strictly from **dev-split** questions via `training/build_data.py`; **test-split** evaluation questions (`n=28`) are excluded.
  - Hard negatives (same chapter) and easy negatives (different chapter) explicitly exclude the gold page and +/- 1 adjacent pages to prevent near-duplicate leakage.
  - Includes a 10% label-noise audit export (`label_noise_audit.csv`).
- **Evaluation Status**: **Not trained or evaluated yet** (pending Phase `G1-test` Colab T4 training run and `evals/run_eval.py --variant agentic_distilled --split test`). No benchmark claims are reported until real runs complete.
- **Limitations**:
  - Unlike the LLM grader, the binary classifier outputs probabilities without natural-language missing-term critiques or false-premise flags; retries use a generic domain-terminology rewrite instruction.
