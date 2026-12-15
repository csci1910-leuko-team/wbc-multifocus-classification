# Experimental methodology

The fixed slide split allocates 18,041 training cells, 4,075 validation cells and 3,657 reserved test cells. All ten focal images stay with their cell. Patient separation is unverified. Gradient boosting evaluates **all 4,075 validation cells**. CNNs use 2,178 validation cells for development and the other **1,897 for internal audit**. Their scores and the boosting scores measure different populations.

| Experiment | Design | Recorded finding and decision |
|---|---|---|
| Gradient boosting | Plane 0 resized to 64 x 64. RGB means, deviations, eight bins per channel and two grayscale differences. Histogram gradient boosting, 15 leaves and up to 100 iterations. | Test accuracy 50.63%, macro-F1 0.2710. Midrange red intensity ranked first in both correct and incorrect held-out test SHAP samples. Whole-crop features motivated testing spatial models. |
| Small CNN v1 | Full focus-0 crop, 96 x 96. Three convolution, normalization, ReLU and pooling blocks (24, 48, 64 channels), global pooling and a linear classifier. | Audit accuracy 72.18%, macro-F1 0.304. Nucleus blur reduced chosen-label probability by 36.3 points for correct cells and 3.2 for errors on the usable development masks. Background effects were small. |
| Small CNN v2 | Same model and training, 128 x 128. | More image detail was hypothesized to preserve morphology. Accuracy fell to 64.36%, macro-F1 reached 0.313. Greater nucleus CAM enrichment did not translate into better overall deferral. |
| Larger CNN v1 | Single full-cell 96 x 96 image. Four residual stages of widths 32, 64, 128 and 192, two blocks each, global pooling and a linear head. | Accuracy 75.28%, macro-F1 0.462. Seed 42 called 125 true blasts immature WBC. This is the matched one-plane reference. |
| Larger CNN v2 | Same backbone and size, ten RGB planes concatenated in focal order. The 30-channel stem adds 7,776 parameters. | Accuracy 78.90%, macro-F1 0.530. At about 80% coverage, calibrated accepted error fell in all three paired seeds. |

CNN runs use AdamW, cross-entropy, 12 epochs and seeds 42, 43 and 44. Select the checkpoint by development macro-F1. Fit a scalar temperature by development negative log-likelihood and select a confidence cutoff for 80% acceptance. Report realized coverage, error among accepted cells and accepted non-blast predictions on true blasts on audit slides. Matched-coverage curves compare ranking at a common workload.

Boosting uses 16 training references with permutation SHAP on 128 random validation cells plus four selected errors. CNN explanations use seed 42 development examples, randomized-weight maps, equal-area regional blur and random deletion. Stain-based nucleus, cytoplasm and background masks are approximate. CAM localization and the probability response to masking measure different properties. Multi-focus occlusion applies the same spatial mask to all ten planes.

External transfer to Bodzas and the final label mapping remain pending. Only compatible single-image configurations can be compared there. DINOv2 and 3D CNN are ongoing experiments.

The four CNN experiments share the exact [cell and slide assignments](../data/validation_split.csv). Development and audit each contain 20 distinct slides, with zero slides in common.


## Additional experiments — Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon)

This section records the subsequent DINOv2, ResNet-34, focal-plane ablation and external validation experiments. The preceding methodology is retained as the original team record; its pending-status statements describe that earlier stage.

### Model design and training

The additional models use the fixed Park slide split (18,041 training, 4,075 validation and 3,657 test cells), 224 x 224 RGB inputs and 18 output classes. Unlike the earlier CNN audit experiments, these results are reported on the reserved test partition. Checkpoints are selected by validation macro-F1.

| Experiment | Design | Recorded test accuracy / macro-F1 (seed 42) |
|---|---|---|
| [DINOv2 single-focus scratch](<../notebooks/(OLD) 07-rhs-dinov2-single-scratch.ipynb>) | Randomly initialized DINOv2-Small, focus 0. | 64.21% / 0.4703 |
| [DINOv2 multi-focus scratch](<../notebooks/(OLD) 08-rhs-dinov2-multi-scratch.ipynb>) | Ten RGB planes stacked into 30 channels. | 69.73% / 0.5277 |
| [DINOv2 single-focus pretrained](../notebooks/4-rhs-dinov2-single-pretrained.ipynb) | Pretrained RGB backbone, focus 0, full fine-tuning. | 83.29% / 0.7149 |
| [DINOv2 multi-focus pretrained V1](<../notebooks/(OLD) 10-rhs-dinov2-multi-pretrained-v1.ipynb>) | Original 30-channel input approach. | 79.44% / 0.6816 |
| [DINOv2 multi-focus pretrained V2](../notebooks/4.1-rhs-dinov2-multi-pretrained-v2-seed42.ipynb) | Shared RGB backbone extracts a 384-dimensional feature per plane; learned softmax attention pools the features. | 86.03% / 0.7507 |
| [ResNet-34 single-focus](../notebooks/5-rhs-resnet34-single-focus.ipynb) | ImageNet-pretrained ResNet-34, focus 0. | 80.42% / 0.6936 |
| [ResNet-34 multi-focus](../notebooks/5.1-rhs-resnet34-multi-focus-seed42.ipynb) | Shared RGB ResNet-34 extracts 512-dimensional features; learned softmax attention pools the ten planes. | 81.95% / 0.7233 |

The original runs use seed 42, 25 epochs, batch size 16, gradient accumulation 4, AdamW, class-weighted cross-entropy, backbone/head learning rates 1e-5/1e-4, weight decay 0.01 and cosine annealing. Evaluation includes classification metrics, confusion matrices, calibration, blast detection and selective prediction. Validation-selected confidence policies are evaluated on test; realized coverage need not equal the 80% validation target.

### Multi-seed evaluation

DINOv2 V2 and multi-focus ResNet-34 were additionally trained with seeds 43 and 44 for 15 epochs, retaining the original 25-epoch cosine schedule. The three-seed test summaries (mean ± sample SD, percentage points) are 86.10 ± 0.50 accuracy and 75.09 ± 0.22 macro-F1 for DINOv2 V2, and 81.40 ± 0.61 accuracy and 71.80 ± 0.88 macro-F1 for ResNet-34. The unequal 25/15/15 epoch budgets limit interpretation as a controlled seed comparison. Other model results above remain single-seed observations.

### Focal-plane ablation

[Notebook 6](../notebooks/6-rhs-dinov2-ablation-study.ipynb) uses the frozen DINOv2 V2 seed-42 checkpoint to evaluate individual planes, focal counts, order invariance and all 120 three-plane combinations. Subsets are selected using validation macro-F1, without retraining. The selected planes [3, 5, 6] achieve 85.94% test accuracy and 76.42% macro-F1, compared with 86.03% and 75.06% for the restored ten-plane baseline. Six tested order configurations yield identical predictions. The three-plane subset reduces the input image count by 70%; runtime savings were not measured. This is exploratory fixed-subset inference, not adaptive acquisition or independently trained subset models.

### External distribution-shift evaluation

[Notebook 7.1](../notebooks/7.1-rhs-dinov2-external-validation-6class-8class.ipynb) evaluates the frozen Park-trained single-focus DINOv2 checkpoint (seed 42, epoch 16) on Bodzas Czech WBC without retraining. The strict six-class protocol includes 10,426 directly matched images; the extended eight-class protocol includes 16,027 images and provisional blast and nucleated-RBC mappings. The original 18-class prediction space is retained and unmatched predictions count as errors. Accuracy/macro-F1 are 67.57%/0.5577 and 57.37%/0.5415, respectively. At raw confidence 0.90, coverage is 52.28% and 43.71%, with accepted accuracy 87.16% and 77.69%. No external calibration is fitted. The protocols overlap, use one checkpoint and differ in class composition; they are not independent seeds or a matched estimate of the Park-to-Bodzas performance drop. These findings support distribution-shift and uncertainty analysis, not clinical safety claims.

See [experiment records](../experiments/README.md), [numerical results](../experiments/results.csv), [model documentation](../models/README.md) and [interpretability plan](interpretability_plan.md) for supporting evidence. These experiments run through the executed notebooks rather than the shared baseline CLI; fresh-environment reproduction remains unverified.
