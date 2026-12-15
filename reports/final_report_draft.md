# Selective White Blood Cell Classification on Park Microscopy Images
## One focal plane versus ten, with external validation on Bodzas

**Draft for team review**  
**Authors** — Mohammed Zaid (@MometasoneFuroate), Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon), and Syed Rahman (@Syed-ccny-cuny)  
**Course** — CSCI 1910, Deep Neural Networks and AI Applications, Fall 2026  
**Date** — December 15, 2026  
**Repository** — [csci1910-leuko-team/wbc-multifocus-classification](https://github.com/csci1910-leuko-team/wbc-multifocus-classification). The final submission tag is pending.

## Abstract

Does a stack of ten focal images improve white blood cell classification, and can confidence scores help lab technologists decide which cells to review first? We used 25,773 cells from the Park dataset, held out entire microscope slides, and compared gradient boosting, a residual CNN trained from scratch, a pretrained R(2+1)D-18, DINOv2, and ResNet-34. On 3,657 Park test cells, the scratch CNN improved from 71.11 ± 2.87% to 75.08 ± 2.04% accuracy and from 47.86 ± 5.77% to 56.69 ± 3.97% macro-F1 when given ten views. Ten-focus DINOv2 achieved 86.10 ± 0.50% accuracy and 75.09 ± 0.22% macro-F1. These spreads are sample standard deviations across three seeds. In a shared-label comparison, single-focus DINOv2 accuracy fell from 87.15% on Park to 61.13% on Bodzas. Grad-CAM and equal-area blur implicated the nucleus in the scratch CNNs. Frozen 3D CNN features also retained measurable background color information. Extra views helped on Park, including at a matched review workload, but performance and confidence changed on external images. The results support further study of review prioritization with expert oversight.

## 1. Introduction

A digital microscope can capture several images of the same blood cell at different focal depths. Our task starts after a cell has already been located and cropped. The input is either the focus-0 RGB image or the ten ordered views of that cell. The model returns one of the 18 annotations used by Park et al. or flags the example for review according to a confidence policy. A correct accepted prediction agrees with the reference annotation. A deferred prediction adds to the review workload and is counted separately from accepted errors. One practical concern is that a model can be correct on most common cells and still overlook blasts or confuse different forms of immature cells.

The intended stakeholder is a laboratory technologist reviewing cell images. In the workflow we studied, the model could help order that review by putting uncertain cells in a queue. We measured the fraction of cells accepted by the model and the fraction of those predictions that were wrong. We also counted true blasts accepted under another label. A low accepted error rate can coexist with a high workload if the model accepts few examples. For that reason we compare error at the same coverage when assessing whether more focal images would help.

Microscopes have a limited depth of field. A single image can leave a nucleus boundary, its texture, or surrounding cytoplasm out of focus. Staining and acquisition can also change how cells look across datasets. Global color and texture measurements provide an inexpensive baseline, but they discard information about where those features occur. A residual CNN can learn spatial features, a 3D CNN can combine neighboring focal planes, and a pretrained two-dimensional encoder can recognize features in each plane before pooling the stack. The comparison lets us ask whether the additional views are useful and whether architectures that combine them in different ways produce different errors.

We held out microscope slides, kept the focal images of each cell together, and compared models on the same fixed Park test partition wherever test outputs are available. We used a paired test to measure the effect of stacking focal images in the scratch CNN. We also examined which views a fixed DINOv2 checkpoint could do without, which image regions changed the scratch CNNs’ predictions, and whether a Park-trained single-focus checkpoint transferred to a different public dataset. Tables 3–6 give the quantitative results. The study focuses on cell-level classification and simulated review, with no measurement of turnaround time or patient outcomes.

## 2. Related Work

**Park et al. and their public benchmark [1], [2].** Park et al. released 25,773 annotated cells, each with ten focal images, and provided code for a ResNet-34 reference experiment on the same archive we use. The paper reports above 90% accuracy with a random 70/20/10 train, validation and test split. We use the public code and paper as the closest same-data reference and compare focal inputs under a fixed slide-disjoint split, with error measured at different review workloads.

**Matek et al. [3].** Matek and colleagues trained a CNN on more than 18,000 labeled peripheral-blood cells from a cohort that included acute myeloid leukemia and control cases. Their network recognized blast character at the level of the expert comparisons they reported. We address whether additional focal views affect recognition on new Park slides and explicitly track blasts that pass the deferral rule under the wrong label.

**Acevedo et al. [4].** Acevedo and colleagues fine-tuned VGG-16 and Inception-v3 to classify eight categories of peripheral-blood cells captured with a digital morphology analyzer. They reported 96% and 95% overall accuracy, respectively. Our dataset includes 18 annotations and ordered focal stacks, making the scope of the classification task and the evaluation protocol different from their eight-class experiment.

**Bodzas et al. [5].** Bodzas, Kodytek and Zidek released 16,027 annotated normal and pathological cells collected in Ostrava and used a CNN to benchmark image recognition within their dataset. Their paper reports 94.49% overall accuracy in its own classification experiment. We use their images as an external test for a frozen Park-trained model, with explicit label mappings and no fine-tuning on those images.

**Koch et al. [6].** DinoBloom adapts DINOv2 to hematology using more than 380,000 blood and bone-marrow cell images drawn from 13 datasets. Its reported benchmarks include an external Acevedo cell recognition task and an AML subtyping task, where DinoBloom-G reached a weighted F1 of 93.1% in the study’s reported setup. Our DINOv2 experiments ask a different input question: how many focal views of the same Park cell are useful when training and evaluation use a common slide split.

**Geifman and El-Yaniv [7].** They used a rejection rule with trained neural classifiers on CIFAR and ImageNet to measure the trade-off between coverage and error. One ImageNet example obtained about 60% test coverage under their 2% top-five risk target. We use validation-selected confidence thresholds and descriptive test curves to study accepted errors, including blast errors, without transferring their statistical guarantee to microscopy or external data.

Together these references motivate our contribution: we measure how additional focal views affect classification and error at the same review workload on the Park slide-disjoint split, then test the transfer of a single-focus model under explicitly documented external label mappings.

## 3. Data

### 3.1 Park microscopy images

We use version 1 of the [Park main dataset archive](https://doi.org/10.6084/m9.figshare.26781052.v1), released under CC0 [1]. It contains 257,730 JPEG images from 25,773 cells, 214 slides, and 72 patients. Each image is RGB at 200 × 200 pixels. Focus indices 0 through 9 identify views of the same cell. The targets include normal leukocytes, immature cells, blasts, platelet-related categories and image or cell artifacts. The archive contains a separate directory called validation with a different label scheme. Our experiment uses only the main 18-class archive and the repository’s own split manifest. The [dataset instructions](../data/README.md) list the archive, metadata and required directory inputs.

Table 1 records the observed label counts. Segmented neutrophils account for about one third of all cells. At the other extreme, the unknown-WBC label has three examples and none in validation. The total largest-to-smallest count ratio is roughly 2,849 to 1. Slide grouping also makes some uncommon classes unevenly represented across partitions. For example, abnormal lymphocytes have 13 validation examples and 140 test examples. This is one reason to report macro-F1 and class support together. Stable aggregate accuracy does not imply that every class is stable, and a class with one test example gives little information about its performance on future slides.

**Table 1. Park class counts from the fixed split manifest.**

| Label | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Segmented neutrophil | 5,922 | 1,498 | 1,126 | 8,546 |
| Lymphocyte | 2,859 | 650 | 700 | 4,209 |
| Immature WBC | 2,443 | 511 | 565 | 3,519 |
| Blast | 1,264 | 214 | 384 | 1,862 |
| Band neutrophil | 830 | 224 | 52 | 1,106 |
| Myelocyte | 754 | 174 | 159 | 1,087 |
| Abnormal lymphocyte | 892 | 13 | 140 | 1,045 |
| Eosinophil | 611 | 291 | 96 | 998 |
| Monocyte | 712 | 161 | 116 | 989 |
| Smudge | 643 | 64 | 75 | 782 |
| Metamyelocyte | 375 | 84 | 47 | 506 |
| Platelet aggregate | 300 | 35 | 69 | 404 |
| Artifact | 202 | 113 | 34 | 349 |
| Nucleated RBC | 84 | 6 | 53 | 143 |
| Basophil | 83 | 26 | 18 | 127 |
| Giant platelet | 53 | 4 | 17 | 74 |
| Promyelocyte | 12 | 7 | 5 | 24 |
| Unknown WBC | 2 | 0 | 1 | 3 |
| **Total** | **18,041** | **4,075** | **3,657** | **25,773** |

The committed [data split](../data/data_split.csv) contains a cell ID, slide ID, label and partition on each row. The 18,041 training cells come from 143 slides, the 4,075 validation cells from 40 slides, and the 3,657 test cells from 31 slides. Each slide belongs to one partition. This protects the test from sharing a slide with training, and all ten views of any cell stay together. We do not have a verified patient-level split. Reproduction therefore uses the committed manifest directly rather than generating a new split. Notebook loaders check cell identifiers and archive labels when building their image inputs. The ten focal views are repeated observations by design. We do not claim to have performed a separate near-duplicate or annotation-error audit.

### 3.2 Preprocessing and exploratory observations

Gradient boosting uses a 64 × 64 summary of the focus-0 image. The Larger CNNs use 96 × 96 RGB inputs scaled to [0, 1]. The R(2+1)D-18 run uses the 96 × 96 plan selected by the runtime pilot and normalizes inputs with the Kinetics preprocessing constants. DINOv2 and ResNet-34 use 224 × 224 images and their notebook preprocessing for the pretrained RGB backbones. Train-only class counts supply the weighting or prior adjustments used by those models. The Larger CNNs use unweighted cross-entropy and no color jitter. Preprocessing in an external evaluation follows its Park checkpoint’s recipe.

Before interpreting a model, we inspected the class counts and the visibility of nuclei and cytoplasm in cropped images. Difference in focus within one stack is the variation that the paired scratch comparison is designed to exploit. One useful distinction is between the published class annotation and a region mask estimated for analysis. The region masks are approximate image-derived measurements. Many attempted masks failed quality checks, and passing samples are documented by model and outcome in Section 6. Those mask failures constrain the explanation sample and do not remove the cells from the test metric denominator.

### 3.3 Bodzas external setting

The [Bodzas release](https://doi.org/10.6084/m9.figshare.22680517.v1) contains 16,027 labeled single-cell images across nine source categories and lists CC0 for the version 1 release [5]. The acquisition and preparation come from a different institution in the Czech Republic, and the release provides one image per cell. The Park taxonomy and Bodzas labels are not interchangeable. The six-class strict protocol maps band and segmented neutrophils, basophils, eosinophils, lymphocytes and monocytes. The extended protocol also maps lymphoblasts and myeloblasts to the Park blast class, and normoblasts to nucleated RBC. This yields eight target categories from nine source categories. The original 18-output classifier remains intact. An output outside the shared mapping is still an error. The project uses Bodzas for external testing only.

## 4. Methods

### 4.1 Baselines

**Gradient boosting.** The [non-deep baseline](../notebooks/1-mz-gradient-boosting.ipynb) computes 32 color and texture measurements from one focal image, then fits a histogram-based gradient boosting classifier. The hyperparameters include a maximum of 100 boosting iterations, 15 leaf nodes and a learning rate of 0.1. Each seed selected an iteration through the notebook’s early-stopping routine. Its saved scores are on the full Park validation partition. The feature representation loses spatial relations across the cell and cannot compare depth views. Its simplicity makes it useful for testing whether color and texture alone recover the class distinctions.

**Larger CNN v1 and v2.** The [single-focus baseline](../notebooks/2-mz-larger-cnn-single-focus.ipynb) uses a 2D residual backbone with eight blocks and widths of 32, 64, 128 and 192. The first strided convolution reduces spatial resolution, and global average pooling feeds a linear head with 18 outputs. The model has about 1.94 million parameters. The [ten-focus counterpart](../notebooks/2.1-mz-larger-cnn-multi-focus.ipynb) concatenates the RGB planes in order into 30 channels and increases the first convolution by 7,776 weights. The rest of the backbone and training recipe are shared. Both use AdamW with learning rate 0.001, weight decay 0.0001, batch size 64 and cross-entropy for up to 12 epochs. The best checkpoint is selected by full-validation macro-F1. This provides the most direct comparison in the project between a focus-0 image and a ten-focus stack, with a small unavoidable change to the first layer.

### 4.2 Deep model 1 — R(2+1)D-18

The [final 3D CNN](../notebooks/3-sr-mz-r2plus1d18-multi-focus.ipynb) uses a torchvision R(2+1)D-18 initialized with Kinetics-400 weights. The original architecture factorizes a spatiotemporal kernel into spatial and temporal operations [8]. In our setting, the third dimension is focal depth rather than video time. The model learns in-plane features and combines neighboring views through convolution before pooling and applying the 18-class head. Unlike channel stacking, this design maintains a distinct focus axis within its feature maps. Unlike the two attention-pooling models below, nearby focus indices are related by the convolution itself.

The final T4 configuration resized the ten planes to 96 × 96, used microbatches of four with an effective batch of 16, and trained within an eight-epoch cap identified by a runtime pilot. Training used AdamW with backbone and head learning rates of 0.0002 and 0.0008. The first epoch ran at half those rates, followed by cosine decay. The notebook uses weight decay of 0.0001, mixed precision and a training class log-prior adjustment in the cross-entropy objective. Spatial flips were synchronized across all ten views of a cell. The pilot measured training, I/O and checkpoint time, and its weights were discarded. Each seed selected a checkpoint by validation macro-F1 and fitted its confidence policy on validation. The observed performance concerns this pretrained configuration. It cannot isolate the effect of video pretraining from the 3D architecture.

### 4.3 Deep model 2 — DINOv2

The [single-plane model](../notebooks/4-rhs-dinov2-single-pretrained.ipynb) fine-tunes DINOv2-S on one 224 × 224 image. The [ten-plane model](../notebooks/4.1-rhs-dinov2-multi-pretrained-v2-seed42.ipynb) shares that RGB encoder across planes and uses learned softmax attention to combine their 384-dimensional embeddings before classification. DINOv2 provides a general visual representation learned through self-supervision [9]. We fine-tune the backbone on Park, with an attention head that assigns more weight to some views of a cell than others. The pooling rule has no explicit cross-focal sequence model. This differs from the R(2+1)D-18, where the order and local adjacency of views are built into the convolution.

The recorded training configuration uses class-weighted cross-entropy, AdamW with backbone and head learning rates 0.00001 and 0.0001, weight decay 0.01, cosine annealing and batch size 16 with four-step gradient accumulation in the original run. The checkpoints were selected by validation macro-F1. The experiment log records the exact seed-specific training recipes. We also reference the archived scratch and 30-channel DINOv2 runs in Section 5.4 to distinguish the effect of adding views from the effect of preserving the pretrained RGB input.

### 4.4 Deep model 3 — ResNet-34

The [single-focus ResNet-34](../notebooks/5-rhs-resnet34-single-focus.ipynb) starts from ImageNet-1K weights and classifies one plane. The [ten-focus model](../notebooks/5.1-rhs-resnet34-multi-focus-seed42.ipynb) shares the pretrained convolutional encoder across planes. A learned attention module pools the 512-dimensional embeddings and the classifier predicts the cell label. Residual convolutions encode local spatial features [10]. The multi-focus fusion is closer to DINOv2 than to the 3D CNN, so the comparison contrasts two types of pretrained spatial encoder under a similar fusion strategy.

The original run used 224 × 224 RGB images, class-weighted cross-entropy, AdamW, backbone and head learning rates 0.00001 and 0.0001, weight decay 0.01, cosine annealing and batch size 16 with four-step gradient accumulation. Validation macro-F1 selects the checkpoint. Separate notebooks record the later seeds and their saved histories. The common test partition permits a descriptive ranking across architecture families. Differences in pretraining, input resolution and seed-specific training duration prevent attributing that ranking to an architecture component alone.

### 4.5 Model selection and tuning

Table 2 separates decisions made for architecture comparisons from decisions fitted on validation. The scratch pair was designed to vary focal input. The 3D CNN runtime pilot selected a feasible configuration on the available GPU. The DINOv2 experiments evaluated different input representations as well as scratch and pretrained variants. The focal subset experiment selected fixed subsets using validation macro-F1 with one frozen checkpoint. No final test score was used to select a checkpoint, fit a temperature, or set a threshold.

**Table 2. Selection and confidence rules.**

| Decision | Criterion and data |
|---|---|
| Boosting iteration | Notebook early stopping within the training workflow |
| Neural model checkpoint | Best macro-F1 on the Park validation partition for final-test notebooks |
| 3D CNN runtime plan | Training throughput, decoding and checkpoint timing |
| DINOv2 fixed focal subsets | Validation macro-F1 across enumerated subsets under the frozen checkpoint |
| Confidence calibration | Scalar temperature fitted on Park validation by negative log-likelihood |
| Deferral threshold | Validation maximum-class probability cutoff for about 80% accepted cells; unchanged on test |

## 5. Experiments and Results

### 5.1 Evaluation protocol

Accuracy counts correct labels over all examples. Macro-F1 averages the classwise harmonic mean of precision and recall, giving rare classes more influence than they have in accuracy. We report seed-level sample standard deviations for models trained with seeds 42, 43 and 44. These describe training variation on one fixed split. They do not quantify uncertainty across hospitals or establish statistical significance. Where a class is missing from an evaluation set, the report uses the scoring conventions of the corresponding notebook and lists the class counts so the scope of the result is visible.

Confidence is the maximum softmax probability, with an optional temperature fitted on validation [11]. Dividing logits by a positive scalar leaves the predicted class unchanged while changing the score used for deferral. Coverage is the fraction of cells accepted. Selective risk is the fraction of accepted cells assigned a wrong label. A curve shows what happens as the acceptance cutoff varies on the held-out set. We distinguish a curve comparison at matched coverage from the realized coverage of a single threshold selected on validation. We also inspect test blast errors among accepted examples. That outcome matters even when aggregate risk falls.

### 5.2 Main results

**Table 3. Park results. Values are mean ± sample SD across three seeds. Accuracy, macro-F1, calibrated coverage and selective risk are expressed as percentages. Their sample SDs are in percentage points. Coverage and risk use the validation-selected threshold.**

| Model | Evaluation population | Accuracy | Macro-F1 | Realized coverage | Selective risk |
|---|---|---:|---:|---:|---:|
| Gradient boosting | Validation, 4,075 | 49.11 ± 0.63 | 23.20 ± 0.66 | — | — |
| Larger CNN v1 | Test, 3,657 | 71.11 ± 2.87 | 47.86 ± 5.77 | 84.81 ± 0.70 | 23.10 ± 1.92 |
| Larger CNN v2 | Test, 3,657 | 75.08 ± 2.04 | 56.69 ± 3.97 | 80.62 ± 5.47 | 16.86 ± 3.42 |
| R(2+1)D-18 | Test, 3,657 | 85.12 ± 0.53 | 73.41 ± 0.82 | 74.71 ± 0.56 | 6.08 ± 0.71 |
| DINOv2 ten focus | Test, 3,657 | 86.10 ± 0.50 | 75.09 ± 0.22 | 73.87 ± 1.12 | 4.84 ± 0.26 |
| ResNet-34 ten focus | Test, 3,657 | 81.40 ± 0.61 | 71.80 ± 0.88 | 79.93 ± 1.62 | 12.67 ± 1.90 |

Gradient boosting appears in the table because it is the established baseline. Its saved run does not include final-test scores, so we do not calculate a test improvement against it. The scratch CNN values come from the executed final-test notebooks. Their older audit values are retained in the experiment log as historical evidence from a different population. The pretrained rows come from the executed R(2+1)D-18 run and the DINOv2 and ResNet-34 multi-seed summaries.

Adding ten views to the scratch model improved mean accuracy by 3.97 percentage points and macro-F1 by 8.83 points. The paired seed standard deviations for those changes were 3.48 and 9.69 points. The accuracy shift was slightly larger than its paired spread. The larger paired spread for macro-F1 suggests that the magnitude of the gain varied substantially with the seed. The pretrained models outperformed both scratch CNNs in these saved test runs. DINOv2 had the strongest aggregate results, though its 0.98-point accuracy lead over R(2+1)D-18 was small compared with its 4.70-point lead over ResNet-34. Fine differences between models should be understood in the context of different pretraining and training recipes and the shared test slides.

![Paired test risk–coverage curves for the scratch CNNs](final_report_assets/larger-cnn-paired-risk-coverage.png)

**Figure 1.** Paired temperature-scaled Park test risk–coverage curves for the single-focus and ten-focus scratch CNNs. The dashed line marks about 80% coverage. Source: notebook 2.1.

At about 80% realized coverage, the scratch CNN accepted-error rate fell from 21.47% to 16.71%. All three paired seeds favored the ten-focus version at this operating point. This comparison fixes the workload and is distinct from Table 3, where the threshold is frozen on validation and realized coverage differs by model. For example, DINOv2 accepts fewer cells than ResNet-34 under their calibrated validation thresholds while attaining a lower accepted error. The thresholds themselves therefore cannot establish how much better one model would be at the same review workload. Even under its relatively conservative calibrated rule, ten-focus DINOv2 accepted a mean of 43.3 ± 14.8 true blasts per seed under the wrong label out of 384 true test blasts. The R(2+1)D-18 mean was 49.3 ± 3.2. These are accepted missed-blast counts, not errors divided by the subset of blasts that the model accepted.

### 5.3 Training curves

![R(2+1)D-18 training and validation curves](final_report_assets/r2plus1d-training-validation.png)

**Figure 2.** R(2+1)D-18 training loss and validation metrics for seeds 43 and 44, reconstructed from per-epoch values printed in notebook 3. The saved output resumes after seed 42 and does not include its epoch-by-epoch history or validation loss.

The final 3D CNN logs show falling training loss and rising validation macro-F1 in the latter part of the short run. For seed 43 the training loss declined from 0.781 to 0.155, while validation macro-F1 reached 0.731 at epoch 7 and then dropped to 0.711. Seed 44 was still improving on validation at epoch 8, finishing that epoch at 0.717 macro-F1. This difference within a common training cap explains why we checkpoint on validation rather than using the last epoch for every run. It also leaves open whether longer training would help some seeds.

![DINOv2 loss curves by seed](figures/rhs/dinov2-multiseed-analysis/loss_curves.png)

**Figure 3.** DINOv2 training and validation loss by seed. [Validation macro-F1](figures/rhs/dinov2-multiseed-analysis/macro_f1_curves.png) and [accuracy curves](figures/rhs/dinov2-multiseed-analysis/accuracy_curves.png) are available alongside it.

![ResNet-34 loss curves by seed](figures/rhs/resnet34-multiseed-analysis/loss_curves.png)

**Figure 4.** ResNet-34 training and validation loss by seed. [Validation macro-F1](figures/rhs/resnet34-multiseed-analysis/macro_f1_curves.png) and [accuracy curves](figures/rhs/resnet34-multiseed-analysis/accuracy_curves.png) are available alongside it.

Figures 3 and 4 show individual training trajectories through their recorded stopping points. DINOv2’s seed-42 model reached its highest validation macro-F1 at epoch 13, and ResNet-34’s at epoch 16. The runs from different seeds do not have identical horizons. Averaging their late-epoch tails would mix different numbers of observations, so we retain the individual histories. In particular, training loss can continue to improve after the validation checkpoint has peaked, which matters when choosing a policy for rare or difficult classes. The checkpoint selection results and curve files make this behavior inspectable.

### 5.4 Ablation

The [DINOv2 ablation notebook](../notebooks/6-rhs-dinov2-ablation-study.ipynb) varies focal-plane count and order using a single frozen seed-42 ten-focus checkpoint. This answers an inference question: how much of that checkpoint’s performance survives a change to the input views? It does not estimate what would happen if we retrained each subset from scratch. The restored ten-focus model in the ablation run is the reference for its comparisons. It is slightly different numerically from the saved main leaderboard entry.

**Table 4. DINOv2 focal-plane ablation on the Park test set. One frozen seed; across-seed SD is unavailable.**

| Factor | Setting | Accuracy (%) | Macro-F1 (%) |
|---|---|---:|---:|
| Focal count | One plane, [3] | 77.17 | 63.85 |
| Focal count | Three planes, [3, 5, 6] | 85.94 | 76.42 |
| Focal count | Five planes, [1, 2, 3, 5, 6] | 85.81 | 76.23 |
| Focal count | All ten, restored reference | 86.03 | 75.06 |
| Order | Six tested order configurations | 100% prediction agreement | — |

All 120 three-plane combinations were evaluated on validation. The selected [3, 5, 6] subset retained nearly all test accuracy and was 1.36 points higher in test macro-F1 than the restored ten-plane reference. A single selected plane lost almost nine accuracy points. The three-plane result uses 70% fewer input images. We did not measure a corresponding runtime gain or evaluate the subset across all training seeds. The order experiment found identical predictions across the six permutations. This matches the design of shared encoding followed by attention pooling without a focal position signal. The same result cannot be assumed for a 3D CNN, whose convolution uses neighboring planes.

The historical DINOv2 experiments provide complementary evidence about pretraining and fusion. At seed 42, the pretrained single-focus configuration scored 83.29% accuracy and 71.49% macro-F1 compared with 64.21% and 47.03% from the scratch single-focus run. The original pretrained ten-focus 30-channel design reached 79.44% accuracy, below the pretrained single-focus model, while the shared-RGB attention design reached 86.03%. These are useful contrasts between recorded recipes, and their different input adapters and initialization prevent interpreting the whole series as a controlled single-factor experiment. The dedicated count and order tests provide the cleaner comparisons.

### 5.5 Distribution shift

Only compatible single-focus DINOv2 checkpoints were evaluated externally in the saved project evidence. The fixed ten-plane models require a stack, which the Bodzas release lacks. The boosting and scratch single-focus CNN could take one image per cell, but we have no saved external scores for them. We therefore cannot rank how much every model deteriorated under shift.

**Table 5. Bodzas evaluation, one checkpoint per protocol. The Park-shared comparison and the strict/extended comparison are separate runs.**

| Run | Population | Cells | Accuracy (%) | Macro-F1 (%) |
|---|---|---:|---:|---:|
| Syed, shared labels | Park test cells with mapped labels | 2,545 | 87.15 | 82.06 |
| Syed, shared labels | Bodzas, eight mapped labels | 16,027 | 61.13 | 60.37 |
| Rejuyan, source checkpoint | Park test, all 18 labels, contextual | 3,657 | 83.29 | 71.49 |
| Rejuyan, strict mapping | Bodzas, six shared labels | 10,426 | 67.57 | 55.77 |
| Rejuyan, extended mapping | Bodzas, eight shared labels | 16,027 | 57.37 | 54.15 |

![Park and Bodzas shared-label comparison](final_report_assets/bodzas-paired-external-comparison.png)

**Figure 5.** Matched-label Park versus Bodzas analysis from notebook 7. Both runs use the frozen Park model’s outputs and the corresponding mapping.

The shared-label comparison decreased by 26.02 percentage points in accuracy and 21.69 points in macro-F1. This controls which labels enter the evaluation, while sampling proportions, imaging, staining and case mix can still differ. The shift changed how much work the confidence policy would send to review. Applying the same Park-calibrated rule yielded 80.28% coverage and 95.45% accepted accuracy on the Park subset, versus 34.30% coverage and 83.92% accepted accuracy on Bodzas. About two thirds of external images would be deferred at that rule, and accepted errors remain. The measured calibration improvement in one external run does not make its operating point reliable for a new site.

In the separate strict/extended evaluation, a raw threshold of 0.90 yielded 52.28% coverage and 87.16% accepted accuracy in the strict cohort and 43.71% coverage and 77.69% accepted accuracy in the extended one. The extended cohort adds difficult categories and provisional mappings, including blast and nucleated RBC. It overlaps with the strict cohort and is not an independent replication. The two external experiments differ in protocol and reported accuracy, and they should not be averaged. Together, they show that the workload and error trade-off observed on Park changes under an external acquisition and annotation process.

## 6. Interpretability and Error Analysis

### 6.1 Expectations

We expected cell morphology, especially the nucleus and surrounding cytoplasm, to matter more than background pixels. We also expected stain and background color to be recoverable from at least some learned features, because those signals vary with slide preparation and are present in every crop. The [original proposal](../docs/proposal.md#7-interpretability-plan) appears in repository commit 198366e. The [standalone interpretability plan](../docs/interpretability_plan.md) first appears in commit 16fc090, with the proposal-only consolidation in 8233972. The standalone document was assembled late. Its commit date cannot establish that the plan was registered before the initial runs. These expectations nevertheless give specific ways to read the evidence: compare nuclear, cytoplasmic and background sensitivity, check against a randomized model, and measure the information available to a small probe apart from the classification task.

### 6.2 Input-level explanations

For gradient boosting we used permutation SHAP [12] with a training background and interpreted the predicted-class probability. The main summary uses 128 randomly sampled validation cells, equally divided between correct and incorrect predictions in this run. The notebook also added targeted examples to the attribution computation, giving 132 cells in total. The third red histogram bin was the largest mean absolute attribution in both groups. Red-channel spread and a green histogram bin also ranked near the top. The high importance of those features on wrong as well as correct predictions suggests that global color alone does not separate many classes. SHAP apportions a model probability among features. With correlated histogram measurements, it cannot identify whether stain, a particular cellular structure or background caused the model’s error.

![SHAP importance on incorrect gradient boosting predictions](figures/gradient_boosting/shap_incorrect.png)

**Figure 6.** Mean absolute SHAP contributions to predicted-class probability for incorrect validation predictions. The [correct-prediction companion plot](figures/gradient_boosting/shap_correct.png) uses the same feature representation and sampling procedure.

For the scratch CNNs we used Grad-CAM [13] to map the original predicted class onto the last convolutional features. We measured enrichment by dividing the fraction of Grad-CAM mass in a region by that region’s fraction of the image. A value of 1 corresponds to attribution proportional to area. We used three approximate regions: nucleus, cytoplasm and background. To check sensitivity to the input, we blurred equally sized sets of pixels from each region and tracked how the original predicted-class probability changed. For the ten-focus model the same spatial mask was applied across all ten planes, so the result tests a cell region across the stack. The masks are proxies and the model still sees some low-frequency structure in a blurred region.

**Table 6. Seed-42 regional analysis on sampled Park test cells. Drops are mean changes in original predicted-class probability, in percentage points.**

| Model and outcome | Usable masks | Nucleus CAM enrichment | Nucleus blur drop | Cytoplasm blur drop | Background blur drop |
|---|---:|---:|---:|---:|---:|
| Larger CNN v1, correct | 49 | 1.77 | 23.52 | 3.44 | −0.49 |
| Larger CNN v1, incorrect | 46 | 1.59 | 10.20 | 9.19 | 1.74 |
| Larger CNN v2, correct | 61 | 1.94 | 23.92 | 3.12 | 0.67 |
| Larger CNN v2, incorrect | 51 | 1.59 | 6.74 | 5.12 | 0.52 |

![Larger CNN v2 regional enrichment and equal-area blur](final_report_assets/larger-cnn-v2-regional-analysis.png)

**Figure 7.** Larger CNN v2, seed 42, Park test subset. The left panel measures where attribution concentrates, and the right panel measures the response to blurring a region.

The nucleus had the greatest attribution enrichment for correct and incorrect predictions in both models. Its removal elicited larger drops on correctly classified cells, especially in the ten-focus version. The incorrectly classified v2 group still had nucleus enrichment near 1.59, but nucleus blur lowered the predicted-class probability by only 6.74 points. These findings do not conflict. The attribution map summarizes spatial concentration. Occlusion measures how much one specific perturbation changes the score. Initial confidence, spatial redundancy, mask quality and the mix of classes can all affect the latter. On these samples, background blurring had a substantially smaller effect than nuclear blurring on correct predictions.

### 6.3 Representation-level analysis

A linear probe asks whether a feature representation contains enough information to estimate a property using a simple prediction rule. We froze the R(2+1)D-18 model and extracted globally pooled features from each of its four residual stages. We then fitted separate ridge regressions to predict the median red, green and blue background channels, the nucleus-to-cell area ratio and nuclear circularity. These targets were measured with approximate masks on sampled images. We selected regularization with slide-grouped folds drawn from training and scored the probes on separate validation slides. The notebook compares a training-mean baseline, a class-only baseline, a feature-only probe and a probe with both features and class labels. This controls for information that could be recovered from the class label alone. The probe uses seeds 42 and 43, the available finalized checkpoints for that analysis.

![R(2+1)D-18 layerwise ridge probes](final_report_assets/r2plus1d-linear-probes.png)

**Figure 8.** Held-out validation R² by residual stage and target. Error bars show sample SD across the two available checkpoint seeds. The horizontal lines are the training-mean and class-only references.

The background color channels were generally easiest to decode in the earlier or middle residual stages. By layer 4, the feature-only probe still obtained R² values of 0.507 ± 0.011 for red, 0.295 ± 0.023 for green, and 0.317 ± 0.047 for blue. For morphology, layer-4 nucleus-to-cell ratio was decodable at R² 0.440 ± 0.056. Nuclear circularity was substantially harder, at 0.058 ± 0.031. The ratio signal was already strong in the first stage. These results show that pooled features retain background color and shape information even when a model can classify cells. They do not show that the classifier uses its background representation. A test that changes background hue while controlling for cell pixels, or directly intervenes on the relevant feature directions, would be needed for that stronger claim.

### 6.4 Sanity checks

We compared the trained maps with maps from randomly initialized weights, following the motivation of Adebayo et al. [14]. The median pixelwise correlation for v2 was −0.103 for correct predictions and −0.166 for incorrect predictions. This provides evidence that the maps depend on the learned weights in this setup. We also blurred top-Grad-CAM pixels and an equal number of random pixels. For correctly classified v2 cells the original class probability fell by 29.34 percentage points when high-attribution pixels were blurred and changed by −0.06 points under random blur. For the incorrectly classified group those drops were 12.83 and 2.10 points. The controls support using the maps to identify image regions to test. They do not make the maps a complete explanation or validate the masks as expert segmentations.

![Representative incorrect 10-focus CNN predictions with trained and random-weight maps](final_report_assets/larger-cnn-v2-gradcam-errors.png)

**Figure 9.** Representative incorrect predictions from the seed-42 ten-focus scratch CNN. The notebook shows the image, proxy regions, trained map and random-weight control.

### 6.5 Errors

![Seed-42 DINOv2 held-out Park confusion matrix](figures/rhs/dinov2-multi-pretrained-v2/confusion_matrix_raw.png)

**Figure 10.** Held-out Park confusion counts for the strongest mean architecture, shown here for the seed-42 ten-focus DINOv2 run.

The seed-42 DINOv2 matrix shows 180 of 384 true blasts labeled immature WBC and 88 of 565 true immature WBCs labeled blast. Segmented neutrophils dominate the test set, and 1,071 of 1,126 were recognized. Other recurring errors include segmented neutrophils called band neutrophils and abnormal lymphocytes called lymphocytes. This is consistent with the hypothesis that nearby categories share appearance cues, particularly among immature cells. Our attribution maps are from a different model family and cannot establish why DINOv2 makes any single error. They make a morphology hypothesis plausible while keeping the source of the explanation explicit.

The external single-focus model also had low blast recall in the shared-label comparison, and its unmatched prediction rate increased from 9.08% on the Park subset to 23.27% on Bodzas. This points to two plausible contributors: continuing difficulty among closely related classes and disagreement between the broader model output space and the external mapping. The experiments do not vary acquisition, stain, prevalence and labeling independently. We cannot assign a fraction of the performance drop to any one of these, including background color. In particular, the probe shows availability of color information, whereas explaining the external errors would require a separate intervention on the model evaluated externally.

## 7. Responsible AI

The model would encounter new scanners, slide preparation and staining procedures in a real laboratory. Class prevalence would also shift with the population and referral process. As discussed in *Dive into Deep Learning* §4.7 [15], a decision rule derived from one distribution can behave differently when its inputs or their relation to the label change. Our frozen-threshold comparison shows both lower accepted accuracy and much lower coverage on Bodzas. This is a reason to assess a review policy on representative local slides, report class-specific workload and error, and monitor changes after any local validation. A threshold that captures a given workload internally cannot be assumed to capture that workload at a new institution.

A foreseeable misuse is for an operator, administrator or software vendor to treat an accepted cell label as clearance to skip expert review. A second is to infer a patient’s diagnosis from individual model predictions. Following the distinction in *Understanding Deep Learning*, Chapter 21 [16], between a system’s reported behavior and the consequences of deploying it, we view these results as research evidence about cell-level review prioritization. A higher-confidence route would still need a defined review protocol. Blasts and other high-consequence errors should be visible in validation and reporting even when aggregate performance looks strong.

One change visible in the final external analysis was to report deferred counts, realized coverage and accepted-error counts alongside overall accuracy at a fixed confidence threshold. This makes the practical trade-off visible: the strict six-class run accepted 5,451 cells and deferred 4,975, with 700 errors among accepted cells. The [responsible-use notes](../docs/responsible-ai.md) record the counts and the expected limits of the operating point. **Draft note:** confirm whether this reporting addition was discussed in the December 1 post before attributing it to that post.

## 8. Discussion

The clearest positive result is the paired scratch CNN comparison. Ten planes made predictions more accurate and reduced accepted error at the same review workload while leaving nearly all of the architecture unchanged. The DINOv2 subset experiment adds a useful qualification. A model can benefit from several distinct focal views without needing every available view at inference. The selected three-plane stack retained most of the ten-plane accuracy with fewer inputs. The likely explanation is that nearby focal planes contain partially redundant information. That explanation should be tested with repeated subset selection and independent slides. It should not be taken to mean that [3, 5, 6] is a universal set of depths for other devices.

The way the model receives extra images also matters. DINOv2 performed worse with the earlier 30-channel adaptation than with pretrained single-plane input, while shared RGB encoding and attention did better. The likely advantage of shared encoding is that it reuses the input representation expected by the pretrained backbone. In the scratch CNN, both variants learn their input filters from the start, and adding channels was helpful. The R(2+1)D-18 provides another successful way to handle a stack, especially when the ordering of focus is meaningful. Its competitive accuracy is evidence that this combination of volumetric modeling and pretraining can work on Park. The present runs do not establish whether its across-plane convolutions, Kinetics initialization or resolution accounts for most of the result.

Several limits constrain interpretation. All Park models share one slide-level split and the evidence does not establish patient-disjointness. Rare classes provide few opportunities to check error patterns. The ablation uses one checkpoint, and the controls for saliency and the linear probes cover limited seed and example sets. Probability calibration and ranking depend on the domain. Even a change that reduces overall selective risk need not reduce accepted missed blasts. Patient-level diagnosis, analyst effort and clinical safety all require an evaluation beyond the saved single-cell notebooks. The most valuable follow-up would test a preregistered review policy on several sites with matched label definitions, and report accepted blast errors at equal coverage along with the total review workload.

## 9. Teamwork

| Member | Declared role | Work streams owned | Main contributions |
|---|---|---|---|
| Mohammed Zaid | Infrastructure and reproducibility | Gradient boosting, Larger CNNs, final R(2+1)D-18, interpretability | [Gradient boosting](../notebooks/1-mz-gradient-boosting.ipynb), [Larger CNN v1](../notebooks/2-mz-larger-cnn-single-focus.ipynb), [Larger CNN v2](../notebooks/2.1-mz-larger-cnn-multi-focus.ipynb), [3D CNN](../notebooks/3-sr-mz-r2plus1d18-multi-focus.ipynb), [linear probes](../notebooks/3.1-mz-r2plus1d18-linear-probes.ipynb) |
| Rejuyan Hossain Shawon | Experimentation | DINOv2 scratch versus pretrained, single-focus versus multi-focus, ResNet-34, focal-plane ablation | [DINOv2 analyses](../notebooks/4.4-rhs-dinov2-multiseed-analysis.ipynb), [ResNet-34 analyses](../notebooks/5.3-rhs-resnet34-multiseed-analysis.ipynb), [ablation study](../notebooks/6-rhs-dinov2-ablation-study.ipynb), [additional external evaluation](../notebooks/7.1-rhs-dinov2-external-validation-6class-8class.ipynb) |
| Syed Rahman | Data engineering and evaluation | Preliminary 3D CNN, external testing and responsible AI | [Archived 3D CNN](<../notebooks/(OLD) 06-sr-3d-cnn.ipynb>), [Bodzas testing](../notebooks/7-sr-dinov2-bodzas-external.ipynb), [responsible-use notes](../docs/responsible-ai.md) |

The team used prior research to decide which experiments were most likely to improve the comparison. For example, pretrained visual encoders and a 3D alternative offered different ways to use the focal stack. Assigning separate work streams allowed team members to pursue those approaches in parallel and compare them on the common split. Mohammed reported that he would keep the workload allocation as it was. The numbered notebook index, saved logits and results files make each contribution and its evaluation population traceable.

**Reproducibility test.** Mohammed Zaid reports that he cloned the repository, reran notebooks, and found that the reproduced results matched their saved outputs, with no errors or differences observed. **Draft note:** add the rerun date, notebook numbers and the outputs or metrics compared so this check can be reproduced independently.

## 10. Conclusion

On held-out Park slides, a stack of ten focal images improved the scratch CNN’s classification and reduced errors at the same review workload, and pretrained ten-focus DINOv2 gave the strongest aggregate results. The substantial loss on Bodzas for the single-focus model shows that the internal results do not transfer directly across acquisition and label changes. The next step is a multi-site, matched-label evaluation with a frozen review policy and an explicit measurement of accepted blast errors and review workload.

## AI-Use Statement

The team used OpenAI ChatGPT and Codex to discuss methods, help develop and debug code, draft documentation, produce figures from saved experiment outputs, and assist with report drafting. Team members chose the evaluation design, ran the experiments, and checked the artifacts. The repository’s [AI usage disclosure](../docs/ai-usage.md) records individual tool use and supporting files. This draft distinguishes measured results, explanations of their scope and items requiring team confirmation.

## References

1. S. Park et al., “A large multi-focus dataset for white blood cell classification,” *Scientific Data*, vol. 11, art. 1106, 2024. [Paper](https://doi.org/10.1038/s41597-024-03938-1) · [Dataset v1](https://doi.org/10.6084/m9.figshare.26781052.v1).
2. S. Park et al., “Multi-focus WBC dataset,” public reference code accompanying the Park dataset. [GitHub repository](https://github.com/seongjinpark34/multi-focus-wbc-dataset).
3. C. Matek et al., “Human-level recognition of blast cells in acute myeloid leukaemia with convolutional neural networks,” *Nature Machine Intelligence*, vol. 1, pp. 538–544, 2019. [Paper](https://doi.org/10.1038/s42256-019-0101-9).
4. A. Acevedo, S. Alférez, A. Merino, L. Puigví, and J. Rodellar, “Recognition of peripheral blood cell images using convolutional neural networks,” *Computer Methods and Programs in Biomedicine*, vol. 180, art. 105020, 2019. [Paper record](https://pubmed.ncbi.nlm.nih.gov/31425939/).
5. A. Bodzas, P. Kodytek, and J. Zidek, “A high-resolution large-scale dataset of pathological and normal white blood cells,” *Scientific Data*, vol. 10, 2023. [Paper](https://doi.org/10.1038/s41597-023-02378-7) · [Dataset collection](https://doi.org/10.6084/m9.figshare.c.6612970.v1).
6. V. Koch et al., “DinoBloom: A Foundation Model for Generalizable Cell Embeddings in Hematology,” *MICCAI*, 2024. [Paper](https://papers.miccai.org/miccai-2024/230-Paper3584.html).
7. Y. Geifman and R. El-Yaniv, “Selective Classification for Deep Neural Networks,” *NeurIPS*, 2017. [Paper](https://arxiv.org/abs/1705.08500).
8. D. Tran et al., “A Closer Look at Spatiotemporal Convolutions for Action Recognition,” *CVPR*, 2018. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Tran_A_Closer_Look_CVPR_2018_paper.html) · [Torchvision R(2+1)D-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r2plus1d_18.html).
9. M. Oquab et al., “DINOv2: Learning Robust Visual Features without Supervision,” arXiv:2304.07193, 2023. [Paper](https://arxiv.org/abs/2304.07193) · [DINOv2-S weights](https://huggingface.co/facebook/dinov2-small).
10. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” *CVPR*, 2016. [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
11. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” *ICML*, 2017. [Paper](https://proceedings.mlr.press/v70/guo17a.html).
12. S. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” *NeurIPS*, 2017. [Paper](https://arxiv.org/abs/1705.07874).
13. R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” *ICCV*, 2017. [Paper](https://arxiv.org/abs/1610.02391).
14. J. Adebayo et al., “Sanity Checks for Saliency Maps,” *NeurIPS*, 2018. [Paper](https://arxiv.org/abs/1810.03292).
15. A. Zhang, Z. C. Lipton, M. Li, and A. J. Smola, *Dive into Deep Learning*, §4.7, “Environment and Distribution Shift.” [Chapter section](https://en-v2.d2l.ai/chapter_linear-classification/environment-and-distribution-shift.html).
16. S. J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, Ch. 21, “Deep learning and ethics.” [Book](https://udlbook.github.io/udlbook/).

## Appendix — Evidence for review

- [Fixed Park split](../data/data_split.csv), [notebook index](../README.md#final-notebook-entry-points) and [figure inventory](figures/index.csv).
- [DINOv2 three-seed CSVs](../experiments/dinov2_multiseed_results/) and [ResNet-34 three-seed CSVs](../experiments/resnet34_multiseed_results/).
- [Larger CNN v1 training curves](final_report_assets/larger-cnn-v1-training.png) and [Larger CNN v2 training curves](final_report_assets/larger-cnn-v2-training.png).
- [Larger CNN v1 test accuracy and F1](final_report_assets/larger-cnn-v1-test-metrics.png), [Larger CNN v2 test accuracy and F1](final_report_assets/larger-cnn-v2-test-metrics.png), and [R(2+1)D-18 test risk–coverage](final_report_assets/r2plus1d-risk-coverage.png) and [test accuracy and F1](final_report_assets/r2plus1d-test-metrics.png).
