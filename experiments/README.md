# Experiment log
Five completed experiments by Mohammed Zaid and eight notebook experiments by Rejuyan Hossain Shawon. See [configurations](configs/) and [machine-readable results](results.csv).
## Evaluation protocol

All current shared-split experiments use the Park multi-focus WBC dataset and the fixed `data_split.csv`: 18,041 training, 4,075 validation and 3,657 test cells, grouped by microscope slide. Gradient boosting uses the full validation set. The four scratch 2D CNN experiments subdivide validation into 2,178 development and 1,897 audit cells by slide. Development is used for epoch selection, calibration and threshold selection. Audit metrics are internal validation results, not final test results. The Czech external dataset is reserved for distribution-shift evaluation.

The final scratch-model comparison uses Larger CNN v1 as the simple neural baseline and Larger CNN v2 as its ten-focus counterpart. The Small CNN entries below document historical runs.

## Individual runs

CNN settings (all four configurations): AdamW, learning rate 0.001, weight decay 0.0001, batch size 64, 12 epochs, cross-entropy, no color jitter. GB settings: HistGradientBoostingClassifier, max_iter=100, max_leaf_nodes=15, learning_rate=0.1, 32 handcrafted features, focus 0, 64×64 images.

| Date (UTC) | Author | Model | Key hyperparameters | Seed | Validation metrics | Notes |
|---|---|---|---|---:|---|---|
| 2026-11-23 | Mohammed Zaid | Gradient boosting | GB settings | 42 | Accuracy 0.4937; macro-F1 0.2351 | Full validation; 26 iterations |
| 2026-11-23 | Mohammed Zaid | Gradient boosting | GB settings | 43 | Accuracy 0.4839; macro-F1 0.2245 | Full validation; 19 iterations |
| 2026-11-23 | Mohammed Zaid | Gradient boosting | GB settings | 44 | Accuracy 0.4957; macro-F1 0.2365 | Full validation; 21 iterations |
| 2026-11-23 | Mohammed Zaid | Small CNN v1 | 96×96, 1 plane, 3 conv blocks; CNN settings | 42 | Development macro-F1 0.255 | Selected epoch 11; |
| 2026-11-23 | Mohammed Zaid | Small CNN v1 | 96×96, 1 plane, 3 conv blocks; CNN settings | 43 | Development macro-F1 0.245 | Selected epoch 12; |
| 2026-11-23 | Mohammed Zaid | Small CNN v1 | 96×96, 1 plane, 3 conv blocks; CNN settings | 44 | Development macro-F1 0.250 | Selected epoch 11;  |
| 2026-11-23 | Mohammed Zaid | Small CNN v2 | 128×128, 1 plane, 3 conv blocks; CNN settings | 42 | Development macro-F1 0.345 | Selected epoch 11; |
| 2026-11-23 | Mohammed Zaid | Small CNN v2 | 128×128, 1 plane, 3 conv blocks; CNN settings | 43 | Development macro-F1 0.306 | Selected epoch 11;  |
| 2026-11-23 | Mohammed Zaid | Small CNN v2 | 128×128, 1 plane, 3 conv blocks; CNN settings | 44 | Development macro-F1 0.274 | Selected epoch 8;  |
| 2026-11-23 | Mohammed Zaid | Larger CNN v1 | 96×96, 1 plane, 8 residual blocks; CNN settings | 42 | Development macro-F1 0.434 | Selected epoch 11;  |
| 2026-11-23 | Mohammed Zaid | Larger CNN v1 | 96×96, 1 plane, 8 residual blocks; CNN settings | 43 | Development macro-F1 0.522 | Selected epoch 11;  |
| 2026-11-23 | Mohammed Zaid | Larger CNN v1 | 96×96, 1 plane, 8 residual blocks; CNN settings | 44 | Development macro-F1 0.477 | Selected epoch 7; |
| 2026-11-23 | Mohammed Zaid | Larger CNN v2 | 96×96, 10 planes, 30 channels, 8 residual blocks; CNN settings | 42 | Development macro-F1 0.619 | Selected epoch 12;  |
| 2026-11-23 | Mohammed Zaid | Larger CNN v2 | 96×96, 10 planes, 30 channels, 8 residual blocks; CNN settings | 43 | Development macro-F1 0.485 | Selected epoch 12;  |
| 2026-11-23 | Mohammed Zaid | Larger CNN v2 | 96×96, 10 planes, 30 channels, 8 residual blocks; CNN settings | 44 | Development macro-F1 0.544 | Selected epoch 12;  |

## Aggregate results (three seeds, mean ± SD)

| Model | Evaluation subset | Accuracy | Macro-F1 | Notes |
|---|---|---:|---:|---|
| Gradient boosting | Full validation | 49.11% ± 0.63 pp | 0.2320 ± 0.0066 | Non-deep baseline; SHAP highlights color features |
| Small CNN v1 | Validation audit | 72.18% ± 0.95 pp | 0.3036 ± 0.0236 | Nucleus-sensitive predictions |
| Small CNN v2 | Validation audit | 64.36% ± 7.52 pp | 0.3129 ± 0.0243 | Resolution ablation; no consistent overall improvement |
| Larger CNN v1 | Validation audit | 75.28% ± 1.25 pp | 0.4623 ± 0.0451 | Increased representation capacity |
| Larger CNN v2 | Validation audit | 78.90% ± 2.74 pp | 0.5298 ± 0.0479 | Multi-focus input improves internal audit performance |

The GB and CNN evaluation subsets differ, so these numbers are not a strictly matched comparison. CNN confidence thresholds are selected on development data, not external dataset.

Source cell and output indexes are zero-based. Mean rows summarize three seeds with sample SD. Individual CNN audit metrics missing from printed outputs are marked unavailable. The v1/v2 prefixes on matched-coverage metrics identify the reference and new model in the source notebook. Final test and external results for the five Mohammed Zaid experiments listed above are pending in this snapshot.


## Rejuyan Hossain Shawon — DINOv2, ResNet-34 and focal-plane ablation

These eight notebook experiments use the same Park slide-disjoint split (18,041 train, 4,075 validation, 3,657 test cells). Unlike the CNN audit runs above, the seven training notebooks use the full validation partition for checkpoint selection, temperature fitting and confidence-threshold selection. The results below are saved test outputs, not validation audit scores. Patient-disjointness has not been established.

### Individual runs (single seed)

Common training settings: 224 × 224 RGB planes, 18 classes, seed 42, 25 epochs, batch size 16, gradient accumulation 4, AdamW, backbone/head learning rates 1e-5/1e-4, weight decay 0.01, class-weighted cross-entropy and cosine annealing. Checkpoints are selected by validation macro-F1. Run dates (UTC) for Rejuyan’s experiments are estimated as two calendar days before the original GitHub upload dates, using the author-confirmed upload dates. Exact execution timestamps were not recorded; these estimates are not verified training dates.

| Run date (UTC) | Author | Model / notebook | Configuration | Seed | Best epoch / validation macro-F1 | Test accuracy | Test macro-F1 | Notes |
|---|---|---|---|---:|---|---:|---:|---|
| 2026-11-22 (estimated) | Rejuyan Hossain Shawon | [DINOv2 scratch, focus 0](<../notebooks/(OLD) 07-rhs-dinov2-single-scratch.ipynb>) | [JSON](configs/rhs/rhs_dinov2_single_scratch.json) | 42 | 20 / 0.4043 | 0.6421 | 0.4703 | Random initialization |
| 2026-11-22 (estimated) | Rejuyan Hossain Shawon | [DINOv2 scratch, 10 planes](<../notebooks/(OLD) 08-rhs-dinov2-multi-scratch.ipynb>) | [JSON](configs/rhs/rhs_dinov2_multi_scratch.json) | 42 | 21 / 0.4852 | 0.6973 | 0.5277 | 30-channel stacking |
| 2026-11-22 (estimated) | Rejuyan Hossain Shawon | [DINOv2 pretrained, focus 0](../notebooks/09-rhs-dinov2-single-pretrained.ipynb) | [JSON](configs/rhs/rhs_dinov2_single_pretrained.json) | 42 | 16 / 0.6913 | 0.8329 | 0.7149 | Full fine-tuning |
| 2026-11-22 (estimated) | Rejuyan Hossain Shawon | [DINOv2 pretrained V1, 10 planes](<../notebooks/(OLD) 10-rhs-dinov2-multi-pretrained-v1.ipynb>) | [JSON](configs/rhs/rhs_dinov2_multi_pretrained_v1.json) | 42 | 19 / 0.6127 | 0.7944 | 0.6816 | Original 30-channel approach |
| 2026-11-27 (estimated) | Rejuyan Hossain Shawon | [DINOv2 pretrained V2, 10 planes](../notebooks/11-rhs-dinov2-multi-pretrained-v2.ipynb) | [JSON](configs/rhs/rhs_dinov2_multi_pretrained_v2.json) | 42 | 13 / 0.7462 | 0.8603 | 0.7507 | Shared RGB backbone; attention pooling |
| 2026-11-29 (estimated) | Rejuyan Hossain Shawon | [ResNet-34 pretrained, focus 0](../notebooks/12-rhs-resnet34-single-focus.ipynb) | [JSON](configs/rhs/rhs_resnet34_single_focus.json) | 42 | 24 / 0.6081 | 0.8042 | 0.6936 | ImageNet-1K V1 |
| 2026-11-29 (estimated) | Rejuyan Hossain Shawon | [ResNet-34 pretrained, 10 planes](../notebooks/13-rhs-resnet34-multi-focus.ipynb) | [JSON](configs/rhs/rhs_resnet34_multi_focus.json) | 42 | 16 / 0.6408 | 0.8195 | 0.7233 | Shared RGB backbone; attention pooling |

### Focal-plane ablation

[Notebook 14](../notebooks/14-rhs-dinov2-ablation-study.ipynb) · [Configuration](configs/rhs/rhs_dinov2_ablation_study.json). Author: Rejuyan Hossain Shawon. Run date (UTC): 2026-12-05 (estimated). Uses the frozen seed-42 V2 checkpoint (epoch 13), cached features and validation macro-F1 to select fixed subsets. No retraining.

| Fixed subset | Test accuracy (%) | Test macro-F1 (%) |
|---|---:|---:|
| [3] | 77.1671 | 63.8479 |
| [3, 5, 6] | 85.9448 | 76.4207 |
| [1, 2, 3, 5, 6] | 85.8080 | 76.2280 |
| All 10 | 86.0268 | 75.0616 |

The exhaustive search evaluated 120 three-plane combinations on validation and selected [3, 5, 6]. Six tested order configurations had 100% test prediction agreement. The three-plane subset uses 70% fewer input images, not a measured runtime reduction. The restored baseline has minor numerical differences from notebook 11; use the restored baseline for within-ablation comparisons.

### Reproduction and limitations

- Use the linked executed notebooks and their JSON records. Run cells in order on a Kaggle GPU environment with the shared split, dataset access and required dependencies; notebook 14 additionally requires the original V2 checkpoint backup. See the notebook-specific paths and instructions.
- The `configs/rhs/` JSON files document notebook runs; they are not yet executable by the shared CLI. Fresh-environment reproduction and exact dependency versions have not been verified.
- All RHS results represent one training seed. No mean, standard deviation or statistical significance is established. Additional seeds are required for main-result reporting under the course rubric.
- The validation-selected 80% coverage target does not guarantee 80% test coverage. Calibration and blast-recall tradeoffs are documented in the notebooks. Focal-count comparisons across separately trained architectures may also change fusion or parameter count.
- The ablation is exploratory inference-time subset evaluation, not adaptive acquisition or independently trained subset models. Avoid further test-driven selection.
- External validation is excluded from this update. Interpretability and clinical safety are not established by these runs.
- The RHS metrics are currently recorded here and in the notebooks; integration into `results.csv` is a separate pending update. Do not compare these test scores directly against the validation-only results above.
