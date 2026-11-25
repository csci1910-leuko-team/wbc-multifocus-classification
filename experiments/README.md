# Experiment log

## Evaluation protocol

All current shared-split experiments use the Park multi-focus WBC dataset and the fixed `data_split.csv`: 18,041 training, 4,075 validation and 3,657 test cells, grouped by microscope slide. Gradient boosting uses the full validation set; CNNs subdivide validation into 2,178 development and 1,897 audit cells by slide. Development is used for epoch selection, calibration and threshold selection. Audit metrics are internal validation results, not final test results. The Czech external dataset is reserved for distribution-shift evaluation.

## Individual runs

CNN settings (all four configurations): AdamW, learning rate 0.001, weight decay 0.0001, batch size 64, 12 epochs, cross-entropy, no color jitter. GB settings: HistGradientBoostingClassifier, max_iter=100, max_leaf_nodes=15, learning_rate=0.1, 32 handcrafted features, focus 0, 64×64 images.

| Date (UTC) | Author | Model | Key hyperparameters | Seed | Validation metrics | Notes |
|---|---|---|---|---:|---|---|
| Date to confirm | Mohammed Zaid | Gradient boosting | GB settings | 42 | Accuracy 0.4937; macro-F1 0.2351 | Full validation; 26 iterations |
| Date to confirm | Mohammed Zaid | Gradient boosting | GB settings | 43 | Accuracy 0.4839; macro-F1 0.2245 | Full validation; 19 iterations |
| Date to confirm | Mohammed Zaid | Gradient boosting | GB settings | 44 | Accuracy 0.4957; macro-F1 0.2365 | Full validation; 21 iterations |
| 2026-11-23 | Mohammed Zaid | Small CNN v1 | 96×96, 1 plane, 3 conv blocks; CNN settings | 42 | Development macro-F1 0.255 | Selected epoch 11; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Small CNN v1 | 96×96, 1 plane, 3 conv blocks; CNN settings | 43 | Development macro-F1 0.245 | Selected epoch 12; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Small CNN v1 | 96×96, 1 plane, 3 conv blocks; CNN settings | 44 | Development macro-F1 0.250 | Selected epoch 11; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Small CNN v2 | 128×128, 1 plane, 3 conv blocks; CNN settings | 42 | Development macro-F1 0.345 | Selected epoch 11; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Small CNN v2 | 128×128, 1 plane, 3 conv blocks; CNN settings | 43 | Development macro-F1 0.306 | Selected epoch 11; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Small CNN v2 | 128×128, 1 plane, 3 conv blocks; CNN settings | 44 | Development macro-F1 0.274 | Selected epoch 8; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Larger CNN v1 | 96×96, 1 plane, 8 residual blocks; CNN settings | 42 | Development macro-F1 0.434 | Selected epoch 11; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Larger CNN v1 | 96×96, 1 plane, 8 residual blocks; CNN settings | 43 | Development macro-F1 0.522 | Selected epoch 11; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Larger CNN v1 | 96×96, 1 plane, 8 residual blocks; CNN settings | 44 | Development macro-F1 0.477 | Selected epoch 7; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Larger CNN v2 | 96×96, 10 planes, 30 channels, 8 residual blocks; CNN settings | 42 | Development macro-F1 0.619 | Selected epoch 12; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Larger CNN v2 | 96×96, 10 planes, 30 channels, 8 residual blocks; CNN settings | 43 | Development macro-F1 0.485 | Selected epoch 12; individual audit metrics to be added from saved CSV |
| 2026-11-23 | Mohammed Zaid | Larger CNN v2 | 96×96, 10 planes, 30 channels, 8 residual blocks; CNN settings | 44 | Development macro-F1 0.544 | Selected epoch 12; individual audit metrics to be added from saved CSV |

## Aggregate results (three seeds, mean ± SD)

| Model | Evaluation subset | Accuracy | Macro-F1 | Notes |
|---|---|---:|---:|---|
| Gradient boosting | Full validation | 49.11% ± 0.63 pp | 0.2320 ± 0.0066 | Non-deep baseline; SHAP highlights color features |
| Small CNN v1 | Validation audit | 72.18% ± 0.95 pp | 0.3036 ± 0.0236 | Nucleus-sensitive predictions |
| Small CNN v2 | Validation audit | 64.36% ± 7.52 pp | 0.3129 ± 0.0243 | Resolution ablation; no consistent overall improvement |
| Larger CNN v1 | Validation audit | 75.28% ± 1.25 pp | 0.4623 ± 0.0451 | Increased representation capacity |
| Larger CNN v2 | Validation audit | 78.90% ± 2.74 pp | 0.5298 ± 0.0479 | Multi-focus input improves internal audit performance |

The GB and CNN evaluation subsets differ, so these numbers are not a strictly matched comparison. CNN confidence thresholds are selected on development data, not the audit or final test set.

## Run provenance

Executed notebook copies used to compile this log: `Gradient_Boosting_Experiment (1).ipynb`, `Small_CNN_v1_Version1 (1).ipynb`, `Small_CNN_Version2 (1).ipynb`, `Larger_CNN_Version1 (1).ipynb`, `Larger_CNN_Version2 (1).ipynb`. Check repository filenames against these copies. CNN per-seed audit metrics are saved in the run output files; the embedded notebook outputs report aggregate audit metrics and individual development macro-F1. Add individual audit metrics from the saved outputs when available. Confirm the gradient boosting execution date and author attribution before submission. Additional teammate experiments should be appended by their owners.
