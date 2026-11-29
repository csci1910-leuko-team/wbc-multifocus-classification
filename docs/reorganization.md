# Local reorganization record

## Layout and phases

| Location | Work completed |
|---|---|
| notebooks/ | Preserved all notebook names, code and outputs. The five numbered notebooks are the experiment records. |
| data/, references/, reports/presentations/ | Kept the canonical slide split and Cookiecutter directories, removed the identical reference split, renamed the two papers and moved the proposal. |
| experiments/, reports/figures/, models/ | Added five archived configurations, 131 result rows, 32 notebook figure exports with source positions and the Drive recovery inventory. Individual CNN audit scores absent from the saved outputs are flagged unavailable. |
| leuko/, leuko/modeling/ | Extracted archive loading, image features, model factories, fitting, calibration, explanations and paired comparisons. Added a five-model command-line entry point and unique output directories. |
| tests/, docs/, repository root | Added data and model checks, methodology, reproduction commands, responsible-use guidance and contributor instructions. Updated the build and development settings. |

## Local verification

All 14 automated tests passed on CPU. The five configuration preflights use the actual shared split. Other tests cover archive filtering, plane order, model input/output shape, Grad-CAM, occlusion, calibration and selective metrics. Ruff lint and format checks passed, and the Python package wheel built successfully.

Additional checks matched all 32 exported PNG payloads to the executed notebooks byte for byte. The archived boosting models reproduced saved validation labels for all 4,075 cells at each of three seeds. Extracted features matched saved features on three real cells. Each CNN model factory matched its notebook's logits on an identical synthetic input with identical initialization. This checks architecture extraction. Trained CNN prediction parity awaits the Drive checkpoints. Git verified the original notebooks, data/data_split.csv and docs/checkpoint.md against the original commit.

Full training, GPU execution, fresh Colab dependency installation and historical CNN artifact replay remain unverified. The held-out test set was not evaluated. See [reproducibility](reproducibility.md) for commands and future integration, and [missing files by run](../models/README.md) for the Drive inventory.

## Files changed

Paths below are relative to the repository root. The figure index lists all 32 created PNG paths individually.

- Modified `.gitignore`
- Modified `Makefile`
- Modified `README.md`
- Modified `data/README.md`
- Modified `experiments/README.md`
- Modified `leuko/__init__.py`
- Modified `leuko/config.py`
- Modified `leuko/dataset.py`
- Modified `leuko/features.py`
- Modified `leuko/modeling/predict.py`
- Modified `leuko/modeling/train.py`
- Modified `leuko/plots.py`
- Modified `pyproject.toml`
- Removed from original location `references/41598_2025_Article_28354.pdf`
- Removed from original location `references/WBC Project Proposal.pdf`
- Removed from original location `references/data_split.csv`
- Removed from original location `references/s41598-026-35138-9.pdf`
- Modified `requirements.txt`
- Modified `tests/test_data.py`
- Added `AGENTS.md`
- Added `CONTRIBUTING.md`
- Added `data/external/.gitkeep`
- Added `data/interim/.gitkeep`
- Added `data/processed/.gitkeep`
- Added `data/raw/.gitkeep`
- Added `docs/methodology.md`
- Added `docs/reproducibility.md`
- Added `docs/responsible-ai.md`
- Added `experiments/configs/gradient_boosting.json`
- Added `experiments/configs/larger_cnn_v1.json`
- Added `experiments/configs/larger_cnn_v2.json`
- Added `experiments/configs/small_cnn_v1.json`
- Added `experiments/configs/small_cnn_v2.json`
- Added `experiments/results.csv`
- Added `leuko/gradient_boosting.py`
- Added `leuko/modeling/architectures.py`
- Added `leuko/modeling/comparison.py`
- Added `leuko/pipeline.py`
- Added `models/README.md`
- Added `references/README.md`
- Added `references/karaddi-wbc-classification-heatmaps.pdf`
- Added `references/ullah-multi-cnn-fuzzy-feature-fusion.pdf`
- Added `reports/figures/index.csv`
- Added `reports/presentations/WBC Project Proposal.pdf`
- Added `tests/test_models.py`
- Added `docs/reorganization.md` and the 32 PNG files listed in [the figure index](../reports/figures/index.csv).

- Added data/validation_split.csv with frozen development and audit roles replayed from the four CNN notebooks. The CNN pipeline and preflights consume this file.
