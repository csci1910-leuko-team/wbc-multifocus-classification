# Project Checkpoint — Multi-Focus WBC Classification


Note: We have additional notebooks which have errors and need to be worked on so the models are for the workbooks that work currently

## Pipeline

Download and extract the Park multi-focus WBC dataset following `data/README.md`. Load the fixed `data/data_split.csv` containing 18,041 training, 4,075 validation and 3,657 test cells across 214 microscope slides. Keep all focal images of each cell and all cells from each slide in the same partition. The gradient boosting notebook extracts 32 handcrafted color and texture features from one focal image, trains the classifier and saves validation metrics. The CNN notebooks load the same split, preprocess images, train the models and evaluate classification, interpretability and confidence-based deferral. For CNNs, validation is divided by slide into 2,178 development and 1,897 audit cells. The final test set and independent Czech dataset remain reserved for final evaluation. See the root README for execution instructions.

## Numbers

Results are mean ± standard deviation across seeds 42, 43 and 44.

| Model | Accuracy (%) | Macro-F1 |
|---|---:|---:|
| Gradient boosting | 49.11 ± 0.63 | 0.2320 ± 0.0066 |
| Small CNN v1 (96×96) | 72.18 ± 0.95 | 0.3036 ± 0.0236 |
| Small CNN v2 (128×128) | 64.36 ± 7.52 | 0.3129 ± 0.0243 |
| Larger CNN v1 (1 plane) | 75.28 ± 1.25 | 0.4623 ± 0.0451 |
| Larger CNN v2 (10 planes) | 78.90 ± 2.74 | 0.5298 ± 0.0479 |

Gradient boosting uses full validation; CNNs use the internal validation audit subset. These are not final test results or strictly matched comparisons between gradient boosting and CNNs. Individual runs are documented in `experiments/README.md`.

## Next

- **First deep model and ablation (Mohammed Zaid):** Small CNN v1 and the 96×96 versus 128×128 resolution ablation are complete. The larger residual CNN and its one-plane versus ten-plane comparison are also complete. Higher resolution did not consistently help, whereas multi-focus input improved audit performance.
- **Remaining models:** DINOv2 and a 3D CNN; team ownership to be confirmed.
- **Responsible-AI evaluation (proposed owner: Mohammed Zaid):** Fit temperature scaling and select confidence thresholds on development data targeting 80% coverage. Measure actual coverage, accepted error and the fraction of true blasts incorrectly accepted as non-blasts on held-out test data. Evaluate compatible single-image models on the independent Czech dataset using a predefined shared-label mapping and unchanged thresholds.

## Risk

The main risk is data leakage between partitions, which could inflate performance. We verified that microscope slides do not overlap across the fixed splits. Before final evaluation, check cell and slide identifiers, verify patient-level separation where identifiers are available, and ensure that neither the test nor external data influences model selection or calibration.
