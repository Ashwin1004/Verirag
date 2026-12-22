# Training the Distilled Grader on Free Google Colab (Phase G1)

1. Generate leak-safe training pairs locally (dev split only, excludes +/- 1 page from gold answers):
   ```powershell
   python training/build_data.py
   ```
   Inspect `training/data/label_noise_audit.csv` manually and verify label quality before training.
2. Open Google Colab with a free **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`).
3. Upload `training/data/grader_pairs.jsonl` (keep private — never upload or commit copyrighted textbook snippets publicly) and `training/train_grader.py`.
4. Install `transformers`, `torch`, `scikit-learn`:
   ```bash
   pip install -q transformers torch scikit-learn
   python train_grader.py --data grader_pairs.jsonl --out-dir distilled_grader --epochs 4
   ```
5. Download the `distilled_grader/` checkpoint folder to `training/artifacts/distilled_grader/` locally (`training/artifacts/` is gitignored).
6. Run evaluation comparison on the `test` split (Phase G1-test):
   ```powershell
   python evals/run_eval.py --variant agentic_distilled --split test
   ```
