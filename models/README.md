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
