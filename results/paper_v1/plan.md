# When is reading the whole page worth it? Run plan (written before the runs, 2026-12-16)

Question: for pages longer than 512 tokens, how do truncation, 512-token windows (stride 128) and whole pages with repeated
position embeddings compare, and does the answer depend on the model?

- Models: `microsoft/layoutlmv3-base`, `microsoft/layoutlmv3-large`, `SCUT-DLVCLab/lilt-roberta-en-base` (no image, and no relative
  position biases, so repeated positions can only be told apart by the boxes). ERNIE-Layout results: `results/long_docs/`.
- Data: VRDU Ad-buy (whole page = 2,048 tokens), VRDU Registration (1,024), RealKIE FCC Invoices (2,048).
- Protocol: `--protocol strict`, the script's fixed recipe (2,000 steps, lr 3e-5, batch 2), seeds 1-5. No tuning per model.
  Large and LiLT whole-page runs use gradient checkpointing (same gradients, less memory).
- Main comparison: whole page against windows, paired t-test over seeds, per model and dataset (9 tests, Holm-corrected).
  We report the result whichever way it goes; truncation is a reference, not the main baseline.
- Analysis: F1 by page length (up to 512, 513-1,024, over 1,024 tokens) and by whether an entity crosses a window edge, from the
  per-document predictions in `docs/` (not committed: they contain dataset text labels only, no words).
- The base runs repeat `results/long_docs/` to obtain per-document predictions and to check that the numbers reproduce.

Prior work that already extended LayoutLMv3 by copying positions (to 1,024): Zhang et al., arXiv 2402.02379.
