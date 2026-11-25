# Project Checkpoint — Multi-Focus WBC Classification


Note: We have additional notebooks which have errors and need to be worked on so the models are for the workbooks that work currently

## Pipeline

Our pipeline starts with the Park multi-focus WBC dataset, using a fixed slide-disjoint train/validation/test split. We first trained a gradient boosting model using 32 handcrafted features and performed SHAP analysis to understand its limitations. We then trained Small CNN v1 to learn spatial features and Small CNN v2 to investigate whether increasing image resolution improves classification. After observing limited improvement, we moved to a deeper residual CNN (Larger CNN v1). Finally, Larger CNN v2 uses all 10 focal images as 30 input channels to investigate the benefits of multi-focus imaging. Throughout these experiments, we use interpretability methods and error analysis to guide our experimental decisions.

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
- **Remaining models:** DINOv2 and Fine tuned Pretrained models; 
- **Responsible-AI evaluation (Mohammed Zaid):** We will evaluate whether our models are overconfident when making incorrect predictions and whether confidence-based rejection can effectively identify cells that should be referred for human review. We will compare accepted error at similar coverage levels, check how frequently blasts are incorrectly classified and accepted without human review, and evaluate confidence calibration using temperature scaling. We will also test compatible models on an independent dataset to determine how well they generalize to unfamiliar data

## Risk

A major risk is that our models may perform well on images from the original dataset but struggle with images collected using different microscopes, staining procedures, or laboratory conditions. Another concern is the limited number of samples for certain cell types, which may result in poor minority-class performance despite high overall accuracy. We will address these risks through external dataset evaluation, per-class error analysis, and confidence-based human deferral.
