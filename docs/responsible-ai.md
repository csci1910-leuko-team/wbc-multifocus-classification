# Responsible use

Technologists would review deferred cells. Count confidently missed blasts and report class support alongside coverage, accepted error and seed variation. An internal workload simulation alone cannot establish safety for clinical deployment. Foreseeable misuse includes accepting a confident label without appropriate expert oversight.

Hospital, microscope, staining and class prevalence can shift confidence calibration. Freeze the shared label mapping and internal operating point before external testing. Record any degradation on the Czech dataset, including rare-class behavior. The two saved Bodzas evaluations measure external transfer for single-focus DINOv2. Proxy region masks can fail selectively; interpret their overlays, pass rates and randomized controls together.


## Additional findings — Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon)

External evaluation of the pretrained single-focus DINOv2 model on the Bodzas Czech WBC dataset was completed without retraining, using the seed 42 checkpoint selected at epoch 16. This provides additional evidence concerning the external transfer question raised above. The original 18-class output space was retained; predictions outside the shared label mapping were counted as incorrect.

| External evaluation metric | Strict six-class | Extended eight-class |
| --- | ---: | ---: |
| Images | 10,426 | 16,027 |
| Accuracy | 67.57% | 57.37% |
| Macro-F1 | 55.77% | 54.15% |
| Expected calibration error (ECE) | 14.96% | 22.19% |
| Unmatched prediction rate | 18.42% | 19.06% |
| Coverage at confidence threshold 0.90 | 52.28% | 43.71% |
| Accepted accuracy | 87.16% | 77.69% |
| Accepted errors | 700 | 1,563 |
| Deferred images | 4,975 | 9,021 |

These results show that high confidence does not guarantee correct classification under external distribution shift. The extended protocol includes mapped blast and nucleated red blood cell categories, which are excluded from the strict protocol. Differences between the protocols reflect both label coverage and case composition; they are not independent repeated trials. The 0.90 threshold is a fixed confidence threshold, not evidence of a clinically validated operating point.

Deferred cells require expert review, and accepted predictions also require appropriate oversight. Blast-specific errors and class support should be reported separately rather than inferred from overall accuracy. The external results come from one checkpoint, so external seed variability and clinical safety remain unestablished. These experiments are research evaluations, not validation for autonomous diagnosis.

Evidence: [external evaluation notebook](../notebooks/7.1-rhs-dinov2-external-validation-6class-8class.ipynb), [experiment log](../experiments/README.md), and [results](../experiments/results.csv).
