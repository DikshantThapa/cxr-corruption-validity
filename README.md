# Do synthetic-corruption benchmarks predict real cross-hospital behaviour of chest X-ray classifiers?

Status: **pre-registration stage.** The protocol is published here, with dated commits, BEFORE any model is trained or any external dataset is scored. No predictions exist yet.

Question: for chest X-ray classifiers trained on one source (NIH ChestX-ray14), does a model's response to synthetic corruptions carry information about its performance at independent external hospitals (OpenI, PadChest, CheXpert) beyond its clean source AUROC?

- `PROTOCOL_v0.4.md`: current design (earlier versions are kept unedited to show how the design changed; see commit history)
- `ELIGIBILITY_MATRIX.md`, `SIM_PLAN.md`, `LITERATURE_NOTES.md`
- `code/`: frozen corruption suite, primary analysis, training script (training script not yet run on data)
- `tests/`: synthetic-data tests

Protocol versions v0.1 to v0.4 were revised after review and a power simulation; this is stated in the paper. Reviews so far were by the author and an AI model (OpenAI Codex), plus AI assistance from Anthropic Claude for drafting and code.

License: MIT. Author: Dikshant Bikram Thapa.
