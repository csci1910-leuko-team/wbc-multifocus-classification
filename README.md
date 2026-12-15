# Selective White Blood Cell Classification Using Multi-Focus Microscopy Images

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

White blood cell classification using multi-focus microscopy images with selective prediction

## Question and team

How much do ten focal views improve white blood cell classification and reduce errors at a fixed review workload? The intended stakeholder is a laboratory technologist prioritizing images for review. We compare one-focus and multi-focus models on held-out Park slides and evaluate a frozen single-focus model on the external Bodzas dataset. [Final report](reports/final_report.md) · [Final presentation](reports/presentation.pdf)

| Member | Work streams |
|---|---|
| Mohammed Zaid (@MometasoneFuroate) | Shared split and reproducibility, gradient boosting, Larger CNNs, final R(2+1)D-18, and interpretability |
| Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon) | DINOv2 scratch and pretrained comparisons, ResNet-34, multi-seed analysis, focal-plane ablation, and additional external evaluation |
| Syed Rahman (@Syed-ccny-cuny) | Preliminary 3D CNN, Bodzas external testing, and responsible AI |

## Setup and reproduce the main results

From a clean checkout, run the standard-library audit below. It reconstructs every row of Table 3 from saved per-seed CSVs and executed notebook summaries, then checks the values against the report.

~~~sh
python -m leuko.report_metrics --check
~~~

For full runs, use Python 3.12 or 3.13 and install the pinned local dependencies. For hosted runs, use the Colab or Kaggle environment referenced by each notebook. Download the original Park ZIP and copy the committed split using the dataset instructions. Colab notebooks expect both in Google Drive. The Kaggle notebooks build a manifest from their dataset inputs. [Dataset setup](data/README.md) · [Reproduction details and checkpoint access](docs/reproducibility.md)

~~~sh
python -m pip install -r requirements.txt
python -m leuko.pipeline --model gradient_boosting --check
python -m pytest -q
~~~

Open the notebooks in the order below. Configure the dataset and result paths in their setup cells, then use Run all. The gradient boosting notebook runs on CPU. Use a GPU runtime for neural models.

| Table 3 row | Notebook run order | Saved result |
|---|---|---|
| Gradient boosting | 1 | Test metrics CSV in the download ZIP |
| Larger CNN v1 | 2 | Test metrics and summary CSVs in the v1 Drive run |
| Larger CNN v2 | 2, then 2.1 | Test metrics and summary CSVs in the v2 Drive run, with the completed v1 folder for the paired comparison |
| R(2+1)D-18 | 3 | Test summary after all three validation-selected policies have been saved |
| DINOv2 ten focus | 4.1, 4.2, 4.3, then 4.4 | Test and calibrated selective summaries from 4.4 |
| ResNet-34 ten focus | 5.1 and 5.2, then 5.3 | Test and calibrated selective summaries from 5.3 |

Mohammed Zaid reported rerunning notebooks after a fresh clone and observing matching results. The date, notebook numbers and compared outputs were not recorded. The saved-output audit reproduces the table from Git-tracked evidence. A fresh training run also needs the original dataset and hosted-runtime paths.

### Final notebook entry points

Use the notebooks for the model or analysis you want to reproduce. The earlier baseline and CNN notebooks use Colab. The executed DINOv2 and ResNet originals include Kaggle inputs or notebook-specific setup cells. Follow the linked notebook's setup and use the saved split.

| No. | Stage |
|---|---|
| 1 | [Gradient boosting and SHAP](notebooks/1-mz-gradient-boosting.ipynb) |
| 2 | [Larger CNN v1, single focus](notebooks/2-mz-larger-cnn-single-focus.ipynb) |
| 2.1 | [Larger CNN v2, ten focus](notebooks/2.1-mz-larger-cnn-multi-focus.ipynb) |
| 3 | [R(2+1)D-18](notebooks/3-sr-mz-r2plus1d18-multi-focus.ipynb) |
| 3.1 | [R(2+1)D-18 linear probes](notebooks/3.1-mz-r2plus1d18-linear-probes.ipynb) |
| 3.2 | [R(2+1)D-18 Grad-CAM and occlusion](notebooks/3.2-mz-r2plus1d18-validation-interpretability.ipynb), optional and requires the requested checkpoints |
| 4 | [DINOv2 pretrained, single focus](notebooks/4-rhs-dinov2-single-pretrained.ipynb) |
| 4.1–4.3 | DINOv2 pretrained, ten focus, [seed 42](notebooks/4.1-rhs-dinov2-multi-pretrained-v2-seed42.ipynb), [seed 43](notebooks/4.2-rhs-dinov2-multi-pretrained-v2-seed43.ipynb) and [seed 44](notebooks/4.3-rhs-dinov2-multi-pretrained-v2-seed44.ipynb) |
| 4.4–4.5 | [DINOv2 three-seed analysis](notebooks/4.4-rhs-dinov2-multiseed-analysis.ipynb) and [training continuation](notebooks/4.5-rhs-dinov2-multi-pretrained-v2-seeds43-44.ipynb) |
| 5 | [ResNet-34 pretrained, single focus](notebooks/5-rhs-resnet34-single-focus.ipynb) |
| 5.1–5.2 | ResNet-34, ten focus, [seed 42](notebooks/5.1-rhs-resnet34-multi-focus-seed42.ipynb) and [seeds 43 and 44](notebooks/5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb) |
| 5.3 | [ResNet-34 three-seed analysis](notebooks/5.3-rhs-resnet34-multiseed-analysis.ipynb) |
| 6 | [DINOv2 focal-plane ablations](notebooks/6-rhs-dinov2-ablation-study.ipynb) |
| 7 | [Bodzas zero-shot evaluation](notebooks/7-sr-dinov2-bodzas-external.ipynb) |
| 7.1 | [DINOv2 six- and eight-class external validation](notebooks/7.1-rhs-dinov2-external-validation-6class-8class.ipynb) |

The [DINOv2 continuation notebook](notebooks/4.5-rhs-dinov2-multi-pretrained-v2-seeds43-44.ipynb) is an entry point for reproducing seeds 43 and 44. The executed notebooks in the table supply the saved results currently in Git. Files beginning with (OLD) are historical experiments kept for provenance.

The final Larger CNN notebooks evaluate 3,657 Park test cells. Run the single-focus notebook first for the paired comparison. The earlier internal-audit runs are archived under (OLD). Each v2 comparison uses its matching v1 run directory. Package commands and environment notes are in [reproducibility](docs/reproducibility.md). See [methodology](docs/methodology.md), [recorded metrics](experiments/results.csv), [figures](reports/figures/index.csv), [responsible AI](docs/responsible-ai.md), the [interpretability plan](docs/interpretability_plan.md) and the [AI usage log](docs/ai-usage.md).

## Project Organization

The Cookiecutter layout uses the importable leuko package for shared code in place of src. The experiments directory stores run configurations and metrics. [Report and figures](reports/README.md)

```
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- Methodology, reproduction instructions and historical checkpoint
├── experiments        <- Run configurations, experiment log and recorded metrics
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         leuko and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── tests              <- Lightweight split, data, model and evaluation checks
│
└── leuko   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes leuko a Python module
    │
    ├── config.py               <- Load experiment configurations
    │
    ├── dataset.py              <- Park archive loading and split verification
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Confidence calibration and selective evaluation
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

## Additional experiments — Rejuyan Hossain Shawon (@Rejuyan-Hossain-Shawon)

The following experiments extend the original baseline work with pretrained and scratch DINOv2, ResNet-34, focal-plane ablation, multi-seed evaluation and external distribution-shift analysis. The Park dataset contains 25,773 cells across 18 classes, with ten focal images per cell. The fixed slide-disjoint split contains 18,041 training, 4,075 validation and 3,657 test cells. Patient-level separation is unverified.

### Executed notebooks

- [(OLD) 07-rhs-dinov2-single-scratch](<notebooks/(OLD) 07-rhs-dinov2-single-scratch.ipynb>)
- [(OLD) 08-rhs-dinov2-multi-scratch](<notebooks/(OLD) 08-rhs-dinov2-multi-scratch.ipynb>)
- [4-rhs-dinov2-single-pretrained](notebooks/4-rhs-dinov2-single-pretrained.ipynb)
- [(OLD) 10-rhs-dinov2-multi-pretrained-v1](<notebooks/(OLD) 10-rhs-dinov2-multi-pretrained-v1.ipynb>)
- [4.2-rhs-dinov2-multi-pretrained-v2-seed43](notebooks/4.2-rhs-dinov2-multi-pretrained-v2-seed43.ipynb)
- [4.3-rhs-dinov2-multi-pretrained-v2-seed44](notebooks/4.3-rhs-dinov2-multi-pretrained-v2-seed44.ipynb)
- [4.1-rhs-dinov2-multi-pretrained-v2-seed42](notebooks/4.1-rhs-dinov2-multi-pretrained-v2-seed42.ipynb)
- [5-rhs-resnet34-single-focus](notebooks/5-rhs-resnet34-single-focus.ipynb)
- [5.2-rhs-resnet34-multi-focus-seeds43-44](notebooks/5.2-rhs-resnet34-multi-focus-seeds43-44.ipynb)
- [5.1-rhs-resnet34-multi-focus-seed42](notebooks/5.1-rhs-resnet34-multi-focus-seed42.ipynb)
- [6-rhs-dinov2-ablation-study](notebooks/6-rhs-dinov2-ablation-study.ipynb)
- [7.1-rhs-dinov2-external-validation-6class-8class](notebooks/7.1-rhs-dinov2-external-validation-6class-8class.ipynb)
- [4.4-rhs-dinov2-multiseed-analysis](notebooks/4.4-rhs-dinov2-multiseed-analysis.ipynb)
- [5.3-rhs-resnet34-multiseed-analysis](notebooks/5.3-rhs-resnet34-multiseed-analysis.ipynb)

### Held-out Park test results

Accuracy and macro-F1 are percentages. Single-run results below use seed 42; they are descriptive, not estimates of seed variability.

| Model | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| DINOv2 single-focus scratch | 64.21 | 47.03 |
| DINOv2 ten-focus scratch | 69.73 | 52.77 |
| DINOv2 single-focus pretrained | 83.29 | 71.49 |
| DINOv2 ten-focus pretrained V1 (30-channel input) | 79.44 | 68.16 |
| DINOv2 ten-focus pretrained V2 (shared RGB attention pooling) | 86.03 | 75.07 |
| ResNet-34 single-focus pretrained | 80.42 | 69.36 |
| ResNet-34 ten-focus pretrained | 81.95 | 72.33 |

### Multi-seed results

| Model | Seeds | Accuracy (mean ± sample SD, %) | Macro-F1 (mean ± sample SD, %) |
|---|---|---:|---:|
| DINOv2 ten-focus pretrained V2 | 42, 43, 44 | 86.10 ± 0.50 | 75.09 ± 0.22 |
| ResNet-34 ten-focus pretrained | 42, 43, 44 | 81.40 ± 0.61 | 71.80 ± 0.88 |

Seed 42 used 25 epochs; seeds 43 and 44 used 15 epochs with the original 25-epoch cosine schedule. These summaries therefore include training-budget differences. The earlier baseline validation/audit results are not directly comparable with these held-out test results.

### Focal-plane ablation

The frozen DINOv2 V2 checkpoint was evaluated with individual planes, different focal counts, six order configurations and all 120 three-plane combinations. The validation-selected subset [3, 5, 6] achieved 85.94% test accuracy and 76.42% macro-F1, compared with 86.03% and 75.06% for the restored ten-plane reference. This uses 70% fewer input images; runtime savings were not measured. This is fixed-subset inference, not adaptive acquisition or separate subset training.

### External validation

The Park-trained single-focus DINOv2 checkpoint (seed 42, epoch 16) was evaluated on Bodzas Czech WBC without retraining. The original 18-class output space was retained.

| Protocol | Images | Accuracy (%) | Macro-F1 (%) | Coverage at 0.90 (%) | Accepted accuracy (%) |
|---|---:|---:|---:|---:|---:|
| Strict six-class | 10,426 | 67.57 | 55.77 | 52.28 | 87.16 |
| Extended eight-class | 16,027 | 57.37 | 54.15 | 43.71 | 77.69 |

The protocols overlap and the extended mapping includes provisional blast and nucleated-RBC matches. These are single-checkpoint results, not independent seeds or evidence of clinical safety.

### Reproducing the additional experiments

Use the original Park archive and fixed split described in [dataset documentation](data/README.md). Open the linked training notebooks in a GPU-enabled notebook environment, configure their dataset and output paths, and execute cells in order. Install dependencies from `requirements.txt` in a compatible environment (`pip install -r requirements.txt` from the repository root); notebook-specific installation cells may also be needed. Run the seed-specific notebooks before the multi-seed analysis notebooks. Ablation and external evaluation require their matching trained checkpoints. Multi-seed analysis requires the saved per-seed results. See [experiment log](experiments/README.md), [recorded metrics](experiments/results.csv), [model inventory](models/README.md), [figure index](reports/figures/index.csv), [methodology](docs/methodology.md), [interpretability plan](docs/interpretability_plan.md), [AI usage](docs/ai-usage.md) and [responsible AI](docs/responsible-ai.md).

The additional experiments currently use notebook implementations, not the reusable `leuko/` baseline pipeline. Integration into that pipeline and the expanded reproducibility documentation are deferred. Fresh-environment reproduction, exact dependency compatibility and checkpoint availability have not been verified.

## Other notebook evidence in the repository

The following additional notebooks are retained for the team report; their final status and attribution should be confirmed by the respective authors.

- [(OLD) 06-sr-3d-cnn](<notebooks/(OLD) 06-sr-3d-cnn.ipynb>)
- [3-sr-mz-r2plus1d18-multi-focus](notebooks/3-sr-mz-r2plus1d18-multi-focus.ipynb)
- [(OLD) DinoBloom_S_10_Focus_Colab](<notebooks/(OLD) DinoBloom_S_10_Focus_Colab.ipynb>)
- [7-sr-dinov2-bodzas-external](notebooks/7-sr-dinov2-bodzas-external.ipynb)
- [(OLD) ResNet50_10_Focus_Colab](<notebooks/(OLD) ResNet50_10_Focus_Colab.ipynb>)
- [4.5-rhs-dinov2-multi-pretrained-v2-seeds43-44](notebooks/4.5-rhs-dinov2-multi-pretrained-v2-seeds43-44.ipynb)
