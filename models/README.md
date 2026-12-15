# Artifacts and missing Drive exports

Gradient boosting produced model_{seed}.joblib, per-cell validation predictions, feature matrices and SHAP arrays. These exist in the local baseline_results directory outside Git. CNN model_{seed}.pt files store trained state and class order. Use the matching architecture, image size and focal-plane configuration for inference. Keep weights outside Git.

| Experiment | Original directory under MyDrive |
|---|---|
| Small CNN v1 | WBC_small_CNN_results/v1/20261123-091107-5e062105 |
| Small CNN v2 | WBC_small_CNN_results/v2/20261123-092803-db5c2624 |
| Larger CNN v1 | WBC_larger_CNN_results/v1/20261123-123530-41de3bee |
| Larger CNN v2 | WBC_larger_CNN_results/v2/20261123-125800-9df9ec2f |

**For each of these four experiments**, retrieve audit_metrics.csv, training_history.csv, validation_roles.csv, run_settings.json, audit_classification_report.json, development_interpretability.json, development_occlusion.csv and development_mask_quality.csv. For each seed (42, 43, 44), also retrieve audit_predictions_{seed}.csv, development_logits_{seed}.csv, risk_coverage_{seed}_raw.csv and risk_coverage_{seed}_temperature_scaled.csv. Keep model_{seed}.pt available separately for inference checks.

**For both v2 experiments**, also retrieve paired_v1_v2_audit.csv, paired_cell_changes.csv, prediction_transitions.csv, per_class_v1_v2.csv and matched_audit_coverage.csv. Small CNN v2 adds v1_nucleus_occlusion_by_confidence.csv. Larger CNN v2 adds blast_immature_confusions.csv. Full run directories are preferable to selected files. The proposal deck is already available under reports/presentations/.

All four folders also contain common_audit_errors.csv and, for this audit with blasts present, blast_precision_recall.csv. Fetch confidence_43.png and confidence_44.png for each run. The notebook-displayed PNGs are already indexed in reports/figures/index.csv. Both larger CNN folders also produced common_development_errors.csv and development_attributions_by_error.csv. Retrieve the complete folders to retain the original saved figure files alongside their tabular inputs.


## DINOv2 and ResNet-34 artifacts (Rejuyan Hossain Shawon)

The following inventory records the original notebook-defined output directories and selected checkpoints. These are run identifiers, not public download links. The supplied repository and multi-seed result archives contain no trained weight files; availability in the original runtime or private backups must be confirmed by the experiment author. Keep trained weights outside Git.

| Training notebook | Output directory under `WBC_MultiFocus/` | Seed | Best epoch | Architecture / input |
|---|---|---:|---:|---|
| [07-rhs-dinov2-single-scratch.ipynb](<../notebooks/(OLD) 07-rhs-dinov2-single-scratch.ipynb>) | `DINOv2_FromScratch_Focus0` | 42 | 20 | Random; RGB plane 0 |
| [08-rhs-dinov2-multi-scratch.ipynb](<../notebooks/(OLD) 08-rhs-dinov2-multi-scratch.ipynb>) | `DINOv2_FromScratch_10Focus` | 42 | 21 | Random; 30-channel stack |
| [4-rhs-dinov2-single-pretrained.ipynb](../notebooks/4-rhs-dinov2-single-pretrained.ipynb) | `DINOv2_Pretrained_Focus0` | 42 | 16 | Pretrained; RGB plane 0 |
| [10-rhs-dinov2-multi-pretrained-v1.ipynb](<../notebooks/(OLD) 10-rhs-dinov2-multi-pretrained-v1.ipynb>) | `DINOv2_Pretrained_10Focus` | 42 | 19 | Pretrained; 30-channel stack |
| [4.1-rhs-dinov2-multi-pretrained-v2-seed42.ipynb](../notebooks/4.1-rhs-dinov2-multi-pretrained-v2-seed42.ipynb) | `DINOv2_Pretrained_10Focus_Attention` | 42 | 13 | Pretrained; shared RGB attention |
| [4.2-rhs-dinov2-multi-pretrained-v2-seed43.ipynb](../notebooks/4.2-rhs-dinov2-multi-pretrained-v2-seed43.ipynb) | `DINOv2_Pretrained_10Focus_Attention_seed43` | 43 | 15 | Pretrained; shared RGB attention |
| [4.3-rhs-dinov2-multi-pretrained-v2-seed44.ipynb](../notebooks/4.3-rhs-dinov2-multi-pretrained-v2-seed44.ipynb) | `DINOv2_Pretrained_10Focus_Attention_seed44` | 44 | 14 | Pretrained; shared RGB attention |
| [5-rhs-resnet34-single-focus.ipynb](../notebooks/5-rhs-resnet34-single-focus.ipynb) | `ResNet34_Pretrained_Focus0` | 42 | 24 | ImageNet; RGB plane 0 |
| [5.1-rhs-resnet34-multi-focus-seed42.ipynb](../notebooks/5.1-rhs-resnet34-multi-focus-seed42.ipynb) | `ResNet34_Pretrained_10Focus_Attention` | 42 | 16 | ImageNet; shared RGB attention |
| [5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb](../notebooks/5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb) | `ResNet34_Pretrained_10Focus_Attention_seed43` | 43 | 15 | ImageNet; shared RGB attention |
| [5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb](../notebooks/5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb) | `ResNet34_Pretrained_10Focus_Attention_seed44` | 44 | 15 | ImageNet; shared RGB attention |

Each training notebook saves `best_model.pt` (selected by validation macro-F1) and `last_checkpoint.pt` (for training continuation). Do not substitute the last checkpoint for the selected checkpoint. Original seed-42 runtime root: `/kaggle/working/WBC_MultiFocus/`; additional seeds 43 and 44: `/content/WBC_MultiFocus/`. These temporary paths may no longer exist.

### Inference contract

- DINOv2 uses `facebook/dinov2-small`; ResNet-34 uses torchvision `IMAGENET1K_V1` initialization. Scratch DINOv2 runs use random initialization.
- All classifiers predict the original 18 Park classes. Restore the checkpoint's exact class order and `class_to_idx`; do not alphabetically reorder logits.
- Resize RGB images to 224 × 224 and use the notebook's ImageNet normalization (mean 0.485, 0.456, 0.406; SD 0.229, 0.224, 0.225). Disable training augmentation for inference.
- Single-focus input is `[B, 3, 224, 224]` (plane 0). Channel-stack input is `[B, 30, 224, 224]` (planes 0–9 in order). Pretrained V1 initializes its expanded patch projection by repeating RGB weights and dividing by 10. Attention models use `[B, F, 3, 224, 224]` with shared RGB encoding and learned softmax focal pooling; normal training uses F=10. These architectures are not interchangeable.
- Load the matching notebook architecture and saved state, use evaluation mode and preserve the original preprocessing and split. Use the corresponding validation-derived calibration and threshold artifacts for selective prediction; do not fit them on test data.
- The [RHS configurations](../experiments/configs/rhs/) document training settings; they are notebook-only records, not supported CLI configurations. Seed 42 used 25 epochs; additional seeds used 15 epochs with the original 25-epoch cosine schedule. See [experiment log](../experiments/README.md) for metrics and mixed-budget limitations.

### Checkpoint reuse and analysis

| Experiment | Required source checkpoint or evidence |
|---|---|
| [Focal-plane ablation](../notebooks/6-rhs-dinov2-ablation-study.ipynb) | DINOv2 V2 seed 42, epoch 13; inference-only focal subsets, no new training. Notebook also expects `data_split.csv`, `multifocus_manifest.csv`, `experiment_config.json`, `test_outputs.npz`, and `test_metrics.csv`. |
| [External validation](../notebooks/7.1-rhs-dinov2-external-validation-6class-8class.ipynb) | Pretrained single-focus DINOv2 seed 42, epoch 16; notebook input `/kaggle/input/datasets/rejuyanhossainshawon/single-model/best_model.pt`. Access to that private or external input is not verified. Frozen model, Bodzas strict six-class and extended eight-class protocols, original 18-class output space, no retraining. |
| [DINOv2 multi-seed analysis](../notebooks/4.4-rhs-dinov2-multiseed-analysis.ipynb) | Existing seeds 42/43/44, selected epochs 13/15/14; [saved CSV evidence](../experiments/dinov2_multiseed_results/). |
| [ResNet-34 multi-seed analysis](../notebooks/5.3-rhs-resnet34-multiseed-analysis.ipynb) | Existing seeds 42/43/44, selected epochs 16/15/15; [saved CSV evidence](../experiments/resnet34_multiseed_results/). |

The analysis notebooks aggregate existing results rather than train new models. For future checkpoint retrieval, retain the original run directory, selected and last checkpoint, configuration, class mapping, split and manifest, training history, validation and test predictions/logits, calibration settings, metrics and figures. Record a SHA-256 checksum for each recovered checkpoint and confirm its seed and selected epoch before use. No checkpoint hashes or fresh inference parity are asserted here because weight files were not supplied.

The numerical evidence is indexed in [results.csv](../experiments/results.csv) and [figure index](../reports/figures/index.csv). These artifacts support review of saved results but do not replace trained weights for inference reproduction. Models are research prototypes, not clinically validated diagnostic systems.
