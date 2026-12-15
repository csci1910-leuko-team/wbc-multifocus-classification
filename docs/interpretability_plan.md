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

## Evidence and outstanding verification

[checkpoint.md](checkpoint.md) records SHAP analysis for gradient boosting. [methodology.md](methodology.md) describes CNN randomized-weight maps, regional blur and random deletion. Consult [the experiment log](../experiments/README.md) and [figure inventory](../reports/figures/index.csv) for saved evidence. The proposal assigns the representation-level probe to the team interpretability workstream; its completed numerical results and its connection to external errors must be verified before claiming completion.

Rejuyan's focal-plane subset and order ablations and external validation provide complementary evidence about input dependence and distribution shift. They do not replace the required representation-level probe or saliency sanity checks. No new interpretability experiment was run to prepare this document.

## Reporting requirements

In the final report, distinguish hypotheses from observed findings, cite the actual figures and quantitative controls, and state any incomplete checks. The course requires the plan to be committed before the methods are run; a late standalone file cannot by itself establish compliance with that requirement.
