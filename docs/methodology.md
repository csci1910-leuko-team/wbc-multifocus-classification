# Experimental methodology

The fixed slide split allocates 18,041 training cells, 4,075 validation cells and 3,657 reserved test cells. All ten focal images stay with their cell. Patient separation is unverified. Gradient boosting evaluates **all 4,075 validation cells**. CNNs use 2,178 validation cells for development and the other **1,897 for internal audit**. Their scores and the boosting scores measure different populations.

| Experiment | Design | Recorded finding and decision |
|---|---|---|
| Gradient boosting | Plane 0 resized to 64 x 64. RGB means, deviations, eight bins per channel and two grayscale differences. Histogram gradient boosting, 15 leaves and up to 100 iterations. | Validation accuracy 49.11%, macro-F1 0.232. Midrange red intensity ranked first in both correct and incorrect SHAP samples. Whole-crop features motivated testing spatial models. |
| Small CNN v1 | Full focus-0 crop, 96 x 96. Three convolution, normalization, ReLU and pooling blocks (24, 48, 64 channels), global pooling and a linear classifier. | Audit accuracy 72.18%, macro-F1 0.304. Nucleus blur reduced chosen-label probability by 36.3 points for correct cells and 3.2 for errors on the usable development masks. Background effects were small. |
| Small CNN v2 | Same model and training, 128 x 128. | More image detail was hypothesized to preserve morphology. Accuracy fell to 64.36%, macro-F1 reached 0.313. Greater nucleus CAM enrichment did not translate into better overall deferral. |
| Larger CNN v1 | Single full-cell 96 x 96 image. Four residual stages of widths 32, 64, 128 and 192, two blocks each, global pooling and a linear head. | Accuracy 75.28%, macro-F1 0.462. Seed 42 called 125 true blasts immature WBC. This is the matched one-plane reference. |
| Larger CNN v2 | Same backbone and size, ten RGB planes concatenated in focal order. The 30-channel stem adds 7,776 parameters. | Accuracy 78.90%, macro-F1 0.530. At about 80% coverage, calibrated accepted error fell in all three paired seeds. |

CNN runs use AdamW, cross-entropy, 12 epochs and seeds 42, 43 and 44. Select the checkpoint by development macro-F1. Fit a scalar temperature by development negative log-likelihood and select a confidence cutoff for 80% acceptance. Report realized coverage, error among accepted cells and accepted non-blast predictions on true blasts on audit slides. Matched-coverage curves compare ranking at a common workload.

Boosting uses 16 training references with permutation SHAP on 128 random validation cells plus four selected errors. CNN explanations use seed 42 development examples, randomized-weight maps, equal-area regional blur and random deletion. Stain-based nucleus, cytoplasm and background masks are approximate. CAM localization and the probability response to masking measure different properties. Multi-focus occlusion applies the same spatial mask to all ten planes.

External transfer to Bodzas and the final label mapping remain pending. Only compatible single-image configurations can be compared there. DINOv2 and 3D CNN are ongoing experiments.

The four CNN experiments share the exact [cell and slide assignments](../data/validation_split.csv). Development and audit each contain 20 distinct slides, with zero slides in common.
