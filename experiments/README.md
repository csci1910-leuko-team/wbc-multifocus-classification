# Experiment log
Five completed experiments by Mohammed Zaid and notebook experiments by Rejuyan Hossain Shawon. See [configurations](configs/) and [machine-readable results](results.csv).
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

## Final Park test runs and analysis

These runs use the 3,657-cell Park test partition. The scratch models select checkpoints and confidence policies on the full 4,075-cell validation set. The earlier audit table below uses a separate evaluation population. [Final report and metrics](../reports/final_report.md#52-main-results)

| Run date (UTC) | Author | Model, settings and evidence | Seed | Selected checkpoint or metric |
|---|---|---|---:|---|
| 2026-12-15 | Mohammed Zaid | [Larger CNN v1](../notebooks/2-mz-larger-cnn-single-focus.ipynb), 96 px, one plane, AdamW 0.001, up to 12 epochs | 42 | Epoch 6, validation macro-F1 0.426 |
| 2026-12-15 | Mohammed Zaid | Larger CNN v1, same settings | 43 | Epoch 11, validation macro-F1 0.511 |
| 2026-12-15 | Mohammed Zaid | Larger CNN v1, same settings | 44 | Epoch 7, validation macro-F1 0.492 |
| 2026-12-15 | Mohammed Zaid | [Larger CNN v2](../notebooks/2.1-mz-larger-cnn-multi-focus.ipynb), 96 px, 10 planes, AdamW 0.001, up to 12 epochs | 42 | Epoch 12, validation macro-F1 0.617 |
| 2026-12-15 | Mohammed Zaid | Larger CNN v2, same settings | 43 | Epoch 12, validation macro-F1 0.498 |
| 2026-12-15 | Mohammed Zaid | Larger CNN v2, same settings | 44 | Epoch 12, validation macro-F1 0.570 |
| Available by 2026-12-01 | Mohammed Zaid | [R(2+1)D-18](../notebooks/3-sr-mz-r2plus1d18-multi-focus.ipynb), Kinetics-400, 96 px, 10 planes, batch 16 effective, up to 8 epochs | 42 | Saved validation-selected checkpoint, included in test summary |
| Available by 2026-12-01 | Mohammed Zaid | R(2+1)D-18, same settings | 43 | Epoch 7, validation macro-F1 0.731 |
| Available by 2026-12-01 | Mohammed Zaid | R(2+1)D-18, same settings | 44 | Epoch 8, validation macro-F1 0.717 |
| Date not recorded | Mohammed Zaid | [3D ridge probes](../notebooks/3.1-mz-r2plus1d18-linear-probes.ipynb), frozen layer features, Park validation evaluation | 42, 43 | Per-layer R² from the saved probe outputs |
| Date not recorded | Syed Rahman | [Bodzas shared-label evaluation](../notebooks/7-sr-dinov2-bodzas-external.ipynb), frozen single-focus DINOv2, eight mapped classes | 42 | Park shared subset 87.15% accuracy, Bodzas 61.13%, with calibrated and raw policies recorded separately |

The executed Larger CNN and 3D CNN notebooks print aggregate test performance across seeds. Individual classifications and training artifacts are saved by the notebooks to their run directories. The [figure inventory](../reports/figures/index.csv) links representative errors, test confusion, calibration, risk–coverage, training histories and interpretability outputs to individual notebook cells.

## Gradient boosting final test

The [executed notebook](../notebooks/1-mz-gradient-boosting.ipynb) scored 50.63% ± 0.65 pp accuracy and 27.10% ± 1.60 pp macro-F1 across seeds 42, 43 and 44 on the 3,657 held-out Park test cells. See the [per-seed metrics](gradient_boosting_test_results/test_metrics.csv) and [archived validation notebook](<../notebooks/(OLD) 1-mz-gradient-boosting.ipynb>).


| Run date (UTC) | Author | Seed | Boosting iterations | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|---:|
| 2026-12-15 | Mohammed Zaid | 42 | 26 | 51.16% | 28.19% |
| 2026-12-15 | Mohammed Zaid | 43 | 19 | 49.90% | 25.27% |
| 2026-12-15 | Mohammed Zaid | 44 | 21 | 50.83% | 27.83% |

## Historical validation and audit results (three seeds, mean ± SD)

| Model | Evaluation subset | Accuracy | Macro-F1 | Notes |
|---|---|---:|---:|---|
| Gradient boosting (archived) | Full validation | 49.11% ± 0.63 pp | 0.2320 ± 0.0066 | Non-deep baseline; SHAP highlights color features |
| Small CNN v1 | Validation audit | 72.18% ± 0.95 pp | 0.3036 ± 0.0236 | Nucleus-sensitive predictions |
| Small CNN v2 | Validation audit | 64.36% ± 7.52 pp | 0.3129 ± 0.0243 | Resolution ablation; no consistent overall improvement |
| Larger CNN v1 | Validation audit | 75.28% ± 1.25 pp | 0.4623 ± 0.0451 | Increased representation capacity |
| Larger CNN v2 | Validation audit | 78.90% ± 2.74 pp | 0.5298 ± 0.0479 | Multi-focus input improves internal audit performance |

The GB and CNN evaluation subsets differ, so these numbers are not a strictly matched comparison. CNN confidence thresholds are selected on development data, not external dataset.

Source cell and output indexes are zero-based. Mean rows summarize three seeds with sample SD. Individual CNN audit metrics missing from printed outputs are marked unavailable. The v1/v2 prefixes on matched-coverage metrics identify the reference and new model in the source notebook. The historical rows above record the original validation and audit runs. The final Gradient Boosting and Larger CNN test results are in the [final report](../reports/final_report.md).


## Rejuyan Hossain Shawon — DINOv2, ResNet-34 and focal-plane ablation

These notebook experiments use the same Park slide-disjoint split (18,041 train, 4,075 validation, 3,657 test cells). Unlike the CNN audit runs above, the seven training notebooks use the full validation partition for checkpoint selection, temperature fitting and confidence-threshold selection. The results below are saved test outputs, not validation audit scores. Patient-disjointness has not been established.

### Original individual runs (seed 42)

Common training settings: 224 × 224 RGB planes, 18 classes, seed 42, 25 epochs, batch size 16, gradient accumulation 4, AdamW, backbone/head learning rates 1e-5/1e-4, weight decay 0.01, class-weighted cross-entropy and cosine annealing. Checkpoints are selected by validation macro-F1. Run dates (UTC) for the original experiments are confirmed by the author.

| Run date (UTC) | Author | Model / notebook | Configuration | Seed | Best epoch / validation macro-F1 | Test accuracy | Test macro-F1 | Notes |
|---|---|---|---|---:|---|---:|---:|---|
| 2026-11-22 | Rejuyan Hossain Shawon | [DINOv2 scratch, focus 0](<../notebooks/(OLD) 07-rhs-dinov2-single-scratch.ipynb>) | [JSON](configs/rhs/rhs_dinov2_single_scratch.json) | 42 | 20 / 0.4043 | 0.6421 | 0.4703 | Random initialization |
| 2026-11-22 | Rejuyan Hossain Shawon | [DINOv2 scratch, 10 planes](<../notebooks/(OLD) 08-rhs-dinov2-multi-scratch.ipynb>) | [JSON](configs/rhs/rhs_dinov2_multi_scratch.json) | 42 | 21 / 0.4852 | 0.6973 | 0.5277 | 30-channel stacking |
| 2026-11-22 | Rejuyan Hossain Shawon | [DINOv2 pretrained, focus 0](../notebooks/4-rhs-dinov2-single-pretrained.ipynb) | [JSON](configs/rhs/rhs_dinov2_single_pretrained.json) | 42 | 16 / 0.6913 | 0.8329 | 0.7149 | Full fine-tuning |
| 2026-11-22 | Rejuyan Hossain Shawon | [DINOv2 pretrained V1, 10 planes](<../notebooks/(OLD) 10-rhs-dinov2-multi-pretrained-v1.ipynb>) | [JSON](configs/rhs/rhs_dinov2_multi_pretrained_v1.json) | 42 | 19 / 0.6127 | 0.7944 | 0.6816 | Original 30-channel approach |
| 2026-11-27 | Rejuyan Hossain Shawon | [DINOv2 pretrained V2, 10 planes](../notebooks/4.1-rhs-dinov2-multi-pretrained-v2-seed42.ipynb) | [JSON](configs/rhs/rhs_dinov2_multi_pretrained_v2.json) | 42 | 13 / 0.7462 | 0.8603 | 0.7507 | Shared RGB backbone; attention pooling |
| 2026-11-29 | Rejuyan Hossain Shawon | [ResNet-34 pretrained, focus 0](../notebooks/5-rhs-resnet34-single-focus.ipynb) | [JSON](configs/rhs/rhs_resnet34_single_focus.json) | 42 | 24 / 0.6081 | 0.8042 | 0.6936 | ImageNet-1K V1 |
| 2026-11-29 | Rejuyan Hossain Shawon | [ResNet-34 pretrained, 10 planes](../notebooks/5.1-rhs-resnet34-multi-focus-seed42.ipynb) | [JSON](configs/rhs/rhs_resnet34_multi_focus.json) | 42 | 16 / 0.6408 | 0.8195 | 0.7233 | Shared RGB backbone; attention pooling |

### Focal-plane ablation

[Notebook 6](../notebooks/6-rhs-dinov2-ablation-study.ipynb) · [Configuration](configs/rhs/rhs_dinov2_ablation_study.json). Author: Rejuyan Hossain Shawon. Run date (UTC): 2026-12-05. Uses the frozen seed-42 V2 checkpoint (epoch 13), cached features and validation macro-F1 to select fixed subsets. No retraining.

| Fixed subset | Test accuracy (%) | Test macro-F1 (%) |
|---|---:|---:|
| [3] | 77.1671 | 63.8479 |
| [3, 5, 6] | 85.9448 | 76.4207 |
| [1, 2, 3, 5, 6] | 85.8080 | 76.2280 |
| All 10 | 86.0268 | 75.0616 |

The exhaustive search evaluated 120 three-plane combinations on validation and selected [3, 5, 6]. Six tested order configurations had 100% test prediction agreement. The three-plane subset uses 70% fewer input images, not a measured runtime reduction. The restored baseline has minor numerical differences from notebook 4.1; use the restored baseline for within-ablation comparisons.

### Reproduction and limitations

- Use the linked executed notebooks and their JSON records. Run cells in order on a Kaggle GPU environment with the shared split, dataset access and required dependencies; notebook 6 additionally requires the original V2 checkpoint backup. See the notebook-specific paths and instructions.
- The `configs/rhs/` JSON files document notebook runs; they are not yet executable by the shared CLI. Fresh-environment reproduction and exact dependency versions have not been verified.
- The original single-seed experiments and ablation remain single-seed results. The two multi-focus models now have three-seed descriptive summaries below; unequal training budgets limit inference about seed variability. No statistical significance is established.
- The validation-selected 80% coverage target does not guarantee 80% test coverage. Calibration and blast-recall tradeoffs are documented in the notebooks. Focal-count comparisons across separately trained architectures may also change fusion or parameter count.
- The ablation is exploratory inference-time subset evaluation, not adaptive acquisition or independently trained subset models. Avoid further test-driven selection.
- External validation is documented below. Interpretability and clinical safety are not established by these runs.
- The original RHS metrics are recorded in `results.csv`; integration of the new results is a separate pending update. Do not compare these test scores directly against the validation-only results above.

### Additional training runs

The four new runs retain the original 25-epoch cosine scheduler but stop after 15 epochs. Other common training settings are as above. Run dates (UTC) are supplied by the experiment author.

| Run date (UTC) | Author | Model / notebook | Configuration | Seed | Epoch budget | Best epoch / validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---:|---:|---|---:|---:|
| 2026-12-14 | Rejuyan Hossain Shawon | [DINOv2 V2](../notebooks/4.2-rhs-dinov2-multi-pretrained-v2-seed43.ipynb) | [JSON](configs/rhs/rhs_dinov2_multi_pretrained_v2_seed43.json) | 43 | 15 | 15 / 0.7316 | 0.8663 | 0.7532 |
| 2026-12-14 | Rejuyan Hossain Shawon | [DINOv2 V2](../notebooks/4.3-rhs-dinov2-multi-pretrained-v2-seed44.ipynb) | [JSON](configs/rhs/rhs_dinov2_multi_pretrained_v2_seed44.json) | 44 | 15 | 14 / 0.7450 | 0.8564 | 0.7488 |
| 2026-12-14 | Rejuyan Hossain Shawon | [ResNet-34 multi-focus](../notebooks/5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb) | [JSON](configs/rhs/rhs_resnet34_multi_focus_seed43.json) | 43 | 15 | 15 / 0.6127 | 0.8075 | 0.7079 |
| 2026-12-14 | Rejuyan Hossain Shawon | [ResNet-34 multi-focus](../notebooks/5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb) | [JSON](configs/rhs/rhs_resnet34_multi_focus_seed44.json) | 44 | 15 | 15 / 0.6273 | 0.8149 | 0.7228 |

### Three-seed test analysis

Author: Rejuyan Hossain Shawon. Analysis dates (UTC): 2026-12-14 for both analyses. [DINOv2 analysis](../notebooks/4.4-rhs-dinov2-multiseed-analysis.ipynb) ([config](configs/rhs/rhs_dinov2_multiseed_analysis.json)); [ResNet-34 analysis](../notebooks/5.3-rhs-resnet34-multiseed-analysis.ipynb) ([config](configs/rhs/rhs_resnet34_multiseed_analysis.json)). These aggregate existing runs, not additional training seeds. Values are mean ± sample SD (percentage points), from the supplied `test_summary.csv` files, on 3,657 Park test cells.

| Model | Accuracy (%) | Macro-F1 (%) | Macro-precision (%) | Macro-recall (%) | Weighted-F1 (%) | Macro-AUROC (%) |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2 V2 | 86.10 ± 0.50 | 75.09 ± 0.22 | 74.84 ± 0.35 | 76.01 ± 0.32 | 86.03 ± 0.47 | 95.45 ± 0.60 |
| ResNet-34 multi-focus | 81.40 ± 0.61 | 71.80 ± 0.88 | 69.19 ± 0.86 | 76.89 ± 1.08 | 82.31 ± 0.56 | 93.09 ± 0.38 |

Seeds 42/43/44 have budgets 25/15/15. Selected epochs are 13/15/14 for DINOv2 and 16/15/15 for ResNet-34. The ResNet-34 seed-42 checkpoint is outside the shorter budget. These are mixed-budget descriptive results, not controlled equal-budget estimates.

### External validation — Bodzas Czech WBC (distribution-shift evaluation)

Author: Rejuyan Hossain Shawon. Run date (UTC): 2026-12-14. [Notebook 7.1](../notebooks/7.1-rhs-dinov2-external-validation-6class-8class.ipynb) · [configuration](configs/rhs/rhs_dinov2_external_validation.json). Frozen pretrained single-focus DINOv2 seed 42, epoch 16 (notebook 4), evaluated on Bodzas Czech WBC without retraining. Original 18-class prediction space is retained; unmatched predictions count as incorrect. Extended mapping includes provisional blast and nucleated-RBC mappings. The two protocols overlap and are not independent seeds.

**Objective and protocol.** Evaluate generalization to a separate microscopy dataset using the Park-trained checkpoint, without external training or fine-tuning. The strict protocol uses six directly matched classes; the extended protocol adds two provisionally mapped target classes. Dataset auditing verified all 16,027 expected images, with no missing images in the extracted class counts.

| External source label | Park target label | Images | Protocol |
|---|---|---:|---|
| Neutrophile Segment | `seg_neutrophil` | 3,201 | Both |
| Neutrophile Band | `band_neutrophil` | 99 | Both |
| Basophile | `basophil` | 1,023 | Both |
| Eosinophile | `eosinophil` | 1,017 | Both |
| Lymphocyte | `lymphocyte` | 3,046 | Both |
| Monocyte | `monocyte` | 2,040 | Both |
| Lymphoblast | `blast` | 2,557 | Extended only (provisional) |
| Myeloblast | `blast` | 2,534 | Extended only (provisional) |
| Normoblast | `n_rbc` | 510 | Extended only (provisional) |

**External test results** (fractions, except image counts and accepted/deferred counts):

| Metric | Strict 6-class | Extended 8-class |
|---|---:|---:|
| Images | 10,426 | 16,027 |
| Accuracy | 0.6757 | 0.5737 |
| Macro-F1 | 0.5577 | 0.5415 |
| Macro-precision | 0.7407 | 0.7266 |
| Macro-recall | 0.6009 | 0.5736 |
| Macro-AUROC | 0.9458 | 0.9552 |
| ECE | 0.1496 | 0.2219 |
| AURC | 0.1356 | 0.2369 |
| Unmatched prediction rate | 0.1842 | 0.1906 |
| Coverage at confidence 0.90 | 0.5228 | 0.4371 |
| Accepted accuracy at confidence 0.90 | 0.8716 | 0.7769 |
| Accepted / deferred | 5,451 / 4,975 | 7,006 / 9,021 |

Macro metrics use the shared target classes. The fixed 0.90 threshold uses raw softmax confidence; no external calibration fitting is performed. These single-checkpoint results do not establish clinical safety. They are distinct from the teammate's external evaluation and should not be pooled as independent seeds. Reproduction requires the original single-focus checkpoint and external data access.

**Findings and responsible-AI implications.** The extended protocol has 10.20 percentage points lower accuracy than the strict protocol, but the cohorts and label mappings differ, so this is not an isolated causal effect of adding classes. At the fixed 0.90 confidence threshold, accepted accuracy rises to 87.16% and 77.69%, respectively, while coverage falls to 52.28% and 43.71%. The remaining images are deferred. This illustrates the accuracy–coverage tradeoff and the need for human review under distribution shift; high confidence alone does not establish clinical reliability. The original Park 18-class test accuracy (83.29%) is contextual only, not a matched-label estimate of the distribution-shift drop. A matched Park comparison and additional external checkpoints would be needed for stronger conclusions.

**Saved evidence.** Notebook 7.1 exports the class mapping, external dataset manifest, external test metrics, per-class classification reports, confusion matrices, ROC curves, reliability and risk–coverage plots, selective prediction results, and evaluation configuration. These outputs support the external evaluation record; the original executed notebook remains the source of evidence. This evaluation is separate from the multi-focus three-seed summaries above.
