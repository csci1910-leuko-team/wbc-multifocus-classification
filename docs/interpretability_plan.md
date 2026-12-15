# Interpretability plan

**Project:** Selective White Blood Cell Classification Using Multi-Focus Microscopy Images

**Documentation date:** 2026-12-15

## Provenance and timing

This standalone document consolidates the existing plan in [proposal.md, Section 7](proposal.md#7-interpretability-plan). The plan below is reproduced from that proposal without changing its expectations, methods or ownership. This file is prepared during final repository documentation, not represented as a new pre-experiment commitment. The supplied repository archive does not include Git history; the original proposal commit and its timing relative to the experiments must be checked separately.

## Original team plan

- **Expectation** — Nuclear shape and texture and surrounding cytoplasm should guide classification. Strong sensitivity to background or stain changes would suggest a shortcut.
- **Input-level method** — Use SHAP for Gradient Boosting and Grad-CAM with equal-area blur for CNNs. Compare joint and single-plane occlusion for R(2+1)D-18.
- **Representation-level method** — Fit a linear probe to predict median background color from frozen, globally pooled R(2+1)D-18 features before the classifier. Fit on training slides and compare validation error with a constant baseline.
- **Sanity checks** — Compare trained and randomized Grad-CAM. Blur the highest-attribution pixels and an equal number of randomly selected pixels. Review proxy masks visually.
- **Link to errors** — Compare correct and incorrect predictions for blasts and low-F1 classes. Check whether similar confusion patterns appear in the external run.
- **Owner** — Mohammed leads interpretability. Syed supplies the external error breakdown.

## Evaluation protocol and evidence

The following clarifies the original plan for final reporting; it is not a claim that additional experiments have been completed.

- Use the fixed slide-disjoint Park split. Fit the representation probe only on training slides and assess it on validation slides against the constant baseline. Do not use external labels to choose models or explanation settings.
- For input-level explanations, compare trained and randomized-weight maps and quantify the prediction response to high-attribution masking versus equal-area random masking. Record the model, seed, split, selected examples and masking procedure. Approximate nucleus, cytoplasm and background masks require visual inspection.
- For the representation-level probe, report the background-color prediction error and baseline error. Decodability of background color alone does not establish that the classifier relies on it.
- Relate explanation findings to class-specific errors, particularly blasts and low-F1 classes, and compare with the held-out Bodzas evaluation. Differences in class mapping and checkpoint must be acknowledged. External performance degradation alone does not establish a background or staining shortcut.

## Rejuyan Hossain Shawon — complementary input-level analysis and robustness

**Contributor:** Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon). This section documents completed complementary experiments; it does not change the original team plan or its ownership.

### Focal-plane importance and input dependence

- **Individual focal-plane importance:** Evaluated the frozen pretrained multi-focus DINOv2 V2 checkpoint (seed 42, epoch 13) using individual focal planes to examine sensitivity to focus depth.
- **Focal-count ablation:** Compared inference using different numbers of focal planes without retraining the model.
- **Focal-order invariance:** Tested six input order configurations; predictions agreed on 100% of test cells for these configurations.
- **Focal-plane subset selection:** Evaluated all 120 three-plane combinations on validation data and selected planes [3, 5, 6]. On the held-out Park test set, this subset achieved 85.94% accuracy and 76.42% macro-F1, compared with 86.03% accuracy and 75.06% macro-F1 for the restored ten-plane baseline. This uses 70% fewer input images, not a measured runtime improvement.

**Evidence:** [Focal-plane ablation notebook](../notebooks/14-rhs-dinov2-ablation-study.ipynb), [configuration](../experiments/configs/rhs/rhs_dinov2_ablation_study.json), and [experiment log](../experiments/README.md). These experiments examine input dependence at the focal-plane level; they do not establish which cellular regions drive predictions or replace saliency controls.

### External validation, uncertainty and error analysis

Evaluated a frozen pretrained single-focus DINOv2 checkpoint (seed 42, epoch 16) on the Bodzas Czech WBC dataset without retraining. The original 18-class output space was retained, with unmatched predictions counted as incorrect. The strict six-class protocol (10,426 images) achieved 67.57% accuracy and 55.77% macro-F1; the extended eight-class protocol (16,027 images) achieved 57.37% accuracy and 54.15% macro-F1.

- Examined per-class errors, confusion matrices, calibration and risk–coverage behavior under distribution shift.
- At a fixed raw confidence threshold of 0.90, strict-protocol coverage was 52.28% with 87.16% accepted accuracy; extended-protocol coverage was 43.71% with 77.69% accepted accuracy.
- These findings demonstrate the observed accuracy–coverage tradeoff and motivate human review of deferred predictions. The overlapping protocols use different class mappings and are not independent seeds. They do not establish clinical safety or a causal staining/background shortcut.

**Evidence:** [External validation notebook](../notebooks/15-rhs-dinov2-external-validation-6class-8class.ipynb), [configuration](../experiments/configs/rhs/rhs_dinov2_external_validation.json), [experiment log](../experiments/README.md), and [figure inventory](../reports/figures/index.csv). This work complements Syed's external error breakdown and Mohammed's interpretability work; it does not replace their assigned tasks or the representation-level probe.

## Evidence and outstanding verification

[checkpoint.md](checkpoint.md) records SHAP analysis for gradient boosting. [methodology.md](methodology.md) describes CNN randomized-weight maps, regional blur and random deletion. Consult [the experiment log](../experiments/README.md) and [figure inventory](../reports/figures/index.csv) for saved evidence. The proposal assigns the representation-level probe to the team interpretability workstream; its completed numerical results and its connection to external errors must be verified before claiming completion.

Rejuyan's focal-plane subset and order ablations and external validation provide complementary evidence about input dependence and distribution shift. They do not replace the required representation-level probe or saliency sanity checks. No new interpretability experiment was run to prepare this document.

## Reporting requirements

In the final report, distinguish hypotheses from observed findings, cite the actual figures and quantitative controls, and state any incomplete checks. The course requires the plan to be committed before the methods are run; a late standalone file cannot by itself establish compliance with that requirement.
