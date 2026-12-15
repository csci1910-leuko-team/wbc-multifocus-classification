# Project Proposal

## Title

**Selective White Blood Cell Classification on Park Microscopy Images: Single-Focus and Multi-Focus Models**

**Team:** Leuko, GitHub organization [csci1910-leuko-team](https://github.com/csci1910-leuko-team)  
**Repository:** [wbc-multifocus-classification](https://github.com/csci1910-leuko-team/wbc-multifocus-classification)  
**Date:** December 1, 2026

| Member | GitHub handle | Primary role | Work streams owned |
|---|---|---|---|
| Mohammed Zaid | @MometasoneFuroate | Infrastructure and reproducibility | Shared split, baselines, residual CNN, R(2+1) CNN, focal-order ablation, interpretability |
| Rejuyan Hossain Shawon | @Rejuyan-Hossain-Shawon | Experimentation |Resnet-34, DINOv2, focal-count ablation|
| Syed Rahman | @Syed-ccny-cuny | Data engineering | Orginnal 3D CNN, external label mapping and distribution-shift evaluation |

## 1. Question and stakeholder

- **Task:** Given one RGB image or ten ordered focal images of a blood cell, predict its annotated class or defer the case for review. For example, Park cell 5362 is labeled blast. An accepted prediction of blast is correct. A deferred cell contributes to the review workload.
- **Stakeholder:** A lab technologist could use a deferral flag to decide which cells to examine first. We will measure how errors change as the model accepts more cells and count blasts that would be accepted under a wrong label.
- **Why deep learning:** The Gradient Boosting baseline summarizes whole-image color and texture. CNNs and vision transformers can retain the spatial arrangement of the nucleus and cytoplasm. Multi-focus models can also use detail that appears at different focal depths.

## 2. Prior work

| Source (with link) | Data | Method | Reported result |
|---|---|---|---|
| [Park et al. (2024)](https://doi.org/10.1038/s41597-024-03938-1) | Park multi-focus WBC images | Fine-tuned ResNet-34 on a random split | Over 90% test accuracy |
| [Bodzas et al. (2023)](https://doi.org/10.1038/s41597-023-02378-7) | 16,027 labeled cells from Ostrava | Custom CNN on resized images with a random split | 94.49% overall accuracy |
| [Matek et al. (2019)](https://doi.org/10.1038/s42256-019-0101-9) | 18,365 peripheral blood cell images from Munich | CNN with five-fold cross-validation | 0.94 myeloblast precision and sensitivity ([class-wise table](https://doi.org/10.1101/564039)) |

We will compare single- and multi-focus models on the same held-out Park slides, measure deferral at matched coverage, and test the selected single-image model at a second hospital.

## 3. Data

- **Source and license** — [Park multi-focus WBC, v1](https://doi.org/10.6084/m9.figshare.26781052.v1) and [Bodzas WBC, v1](https://doi.org/10.6084/m9.figshare.22680517.v1), both released under CC0.
- **Downloaded** — Mohammed has both public downloads. Park is 2.33 GB and Bodzas is 46.25 GB (decimal).
- **Size and format** — Park has 25,773 cells from 214 slides and 72 patients, ten 200 × 200 RGB JPEGs per cell, and 18 labels. Bodzas has 16,027 single-image BMPs in nine categories.
- **Labels** — Segmented neutrophil 8,546, lymphocyte 4,209, immature WBC 3,519, blast 1,862, band neutrophil 1,106, myelocyte 1,087, abnormal lymphocyte 1,045, eosinophil 998, monocyte 989, smudge 782, metamyelocyte 506, platelet aggregate 404, artifact 349, nucleated RBC 143, basophil 127, giant platelet 74, promyelocyte 24, unknown WBC 3. The imbalance ratio is about 2,849:1.
- **Known problems** — Check for duplicate cell IDs, metadata mismatches and missing planes. Group related cells by slide. Patient-level separation remains unverified. Exclude the archive’s auxiliary validation folder and report rare-class support and ambiguous morphology.

## 4. Evaluation plan

- **Splits** — Use the fixed, slide-disjoint [data split](../data/data_split.csv) with 18,041 training cells (70.0%), 4,075 validation cells (15.8%), and 3,657 held-out test cells (14.2%). S
- **Held-out distribution-shift setting** — We choose the best single image model by orginal dataset accuracy and metrics. The current candidate is pretrained focus-0 DINOv2. Syed will freeze the shared-label mapping before Bodzas evaluation, including merging myeloblast and lymphoblast into blast. The Ostrava data comes from different imaging equipment and smear preparation. Keep model weights, temperature and cutoff fixed. Report the included cell count.
- **Primary metric** — Macro-F1 gives each cell class equal weight so common labels do not dominate.
- **Secondary metrics** — Accuracy, per-class F1, confusion matrices and blast precision–recall. Compare raw and temperature-scaled confidence. Set the cutoff for 80% coverage on Park validation, then report realized coverage, accepted error and the fraction of true blasts accepted under a non-blast label. Compare risk at matched coverage. [Guo et al. (2017)](https://proceedings.mlr.press/v70/guo17a.html)
- **Uncertainty** — Report mean ± sample SD across seeds 42, 43 and 44 for finalized runs, including DINOv2.

## 5. Baselines

| Baseline | Model | Input features or representation | Owner |
|---|---|---|---|
| Non-deep | Histogram Gradient Boosting | Focus 0 at 64 × 64, with 32 color and grayscale features | Mohammed |
| Simple neural | Small CNN from scratch | One 96 × 96 RGB image and three convolution blocks | Mohammed |

Always predicting the training majority class, segmented neutrophil, gives **0.0316 macro-F1** across the 17 classes present in full Park validation and **36.76% accuracy**.

## 6. Planned deep models and ablation

| Model | Architecture and input | Pretrained? (which checkpoint) | Why it suits this data | Owner |
|---|---|---|---|---|
| Deep model 1 | 2D residual CNN at 96 × 96, one RGB plane or ten planes stacked as 30 channels | No | Tests extra views with the same spatial backbone | Mohammed |
| Deep model 2 | DINOv2-S at 224 × 224, focus 0 or learned pooling over ten image embeddings | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small), with scratch comparisons | Tests transfer learning and pooling per-plane features | Rejuyan |
| Deep model 3 | R(2+1)D-18 on ten ordered 96 × 96 RGB planes | [Kinetics-400 V1](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.video.r2plus1d_18.html) | Learns spatial and neighboring-plane features through factorized 3D convolutions | Mohammed |

**Ablation:** Change one factor at a time and compare paired validation results across seeds.

| Factor | Settings compared | Expected effect | Owner |
|---|---|---|---|
| Focal-plane count | DINOv2 on one, three, five and ten planes using fixed subsets that include plane 0 | More views may improve macro-F1 and blast recall | Rejuyan |
| Focal-plane order | Ordered versus fixed shuffled input at inference with frozen R(2+1)D-18 weights | Breaking neighboring-plane relationships may reduce performance | Mohammed |

## 7. Interpretability plan

- **Expectation** — Nuclear shape and texture and surrounding cytoplasm should guide classification. Strong sensitivity to background or stain changes would suggest a shortcut.
- **Input-level method** — Use SHAP for Gradient Boosting and Grad-CAM with equal-area blur for CNNs. Compare joint and single-plane occlusion for R(2+1)D-18.
- **Representation-level method** — Fit a linear probe to predict median background color from frozen, globally pooled R(2+1)D-18 features before the classifier. Fit on training slides and compare validation error with a constant baseline.
- **Sanity checks** — Compare trained and randomized Grad-CAM. Blur the highest-attribution pixels and an equal number of randomly selected pixels. Review proxy masks visually.
- **Link to errors** — Compare correct and incorrect predictions for blasts and low-F1 classes. Check whether similar confusion patterns appear in the external run.
- **Owner** — Mohammed leads interpretability. Syed supplies the external error breakdown.

## 8. Responsible use

- **Distribution-shift risk** — New hospitals can differ in stains, microscopes, smear preparation and class prevalence. Track shifts in calibration and rare-class errors.
- **Foreseeable misuse** — A lab could treat an accepted label as a diagnosis or overlook a confidently missed blast. We study deferral as part of a human review workflow.
- **Data terms and privacy** — Both records use CC0. We use public cell crops and dataset identifiers, retain only necessary metadata, and avoid attempts to identify patients.

## 9. Compute, risks and fallback

- **Compute** — Use Colab GPUs and Drive checkpoints. Budget several GPU hours per 25-epoch ten-plane DINOv2 seed and update the estimate after timing an epoch. The eight-epoch R(2+1)D-18 run took about 55 minutes per seed on a T4.
- **Biggest risk** — GPU interruptions could delay remaining DINOv2 seeds and ablations. Review progress December 5. Resume saved runs and prioritize the selected single-image model, both ablations and external evaluation.

## 10. Timeline

| Date | Milestone | Owner |
|---|---|---|
| Tue Nov 24 | Checkpoint, fixed split, baseline validation results | Mohammed |
| Tue Dec 1 | First deep model trained, responsible-use write-up prepared | Team |
| Sat Dec 5 | Review remaining seed runs and freeze external label mapping | Rejuyan and Syed |
| Tue Dec 8 | Complete model runs and ablations, assemble rehearsal deck | Team |
| Tue Dec 15 | Submit report, repository and presentation | Team |

## 11. AI use and references

- **Planned AI use** — Use ChatGPT and Codex for code, diagrams and proposal drafting. Record the tool, purpose, files and team verification in docs/ai-usage.md.
- **References**
  - Park, S., et al. (2024). *A large multi-focus dataset for white blood cell classification*. Scientific Data, 11, 1106. [Paper](https://doi.org/10.1038/s41597-024-03938-1) · [Data](https://doi.org/10.6084/m9.figshare.26781052.v1)
  - Bodzas, A., Kodytek, P., & Zidek, J. (2023). *A high-resolution large-scale dataset of pathological and normal white blood cells*. Scientific Data, 10, 466. [Paper](https://doi.org/10.1038/s41597-023-02378-7) · [Data](https://doi.org/10.6084/m9.figshare.22680517.v1)
  - Matek, C., Schwarz, S., Spiekermann, K., & Marr, C. (2019). *Human-level recognition of blast cells in acute myeloid leukaemia with convolutional neural networks*. Nature Machine Intelligence, 1, 538–544. [Paper](https://doi.org/10.1038/s42256-019-0101-9) · [Class-wise table](https://doi.org/10.1101/564039)
  - Oquab, M., et al. (2024). *DINOv2: Learning robust visual features without supervision*. TMLR. [Paper](https://arxiv.org/abs/2304.07193)
  - Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., & Paluri, M. (2018). *A closer look at spatiotemporal convolutions for action recognition*. CVPR. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Tran_A_Closer_Look_CVPR_2018_paper.html)
  - Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions*. NeurIPS. [Paper](https://arxiv.org/abs/1705.07874)
  - Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization*. ICCV. [Paper](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
  - Adebayo, J., et al. (2018). *Sanity checks for saliency maps*. NeurIPS. [Paper](https://arxiv.org/abs/1810.03292)
  - Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On calibration of modern neural networks*. ICML. [Paper](https://proceedings.mlr.press/v70/guo17a.html)

## Final implementation

The completed project uses the fixed Park split and reports gradient boosting, the Larger CNN pair, R(2+1)D-18, DINOv2 and ResNet-34. The executed focal-plane study tests count and ordering on DINOv2. The single-focus DINOv2 checkpoint was assessed on Bodzas. Interpretability evidence includes SHAP, Grad-CAM, blur controls and linear probes. [Final report](../reports/final_report.md) · [Experiment log](../experiments/README.md)

### Before you submit

- [ ] Proposal sections, work-stream owners and evaluation plans recorded.
- [ ] Commit docs/proposal.md and submit the PDF or repository link on Brightspace.
