# Selective White Blood Cell Classification Using Multi-Focus Microscopy Images

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

White blood cell classification using multi-focus microscopy images with selective prediction

## Team Information

**Team Callsign:** leuko

**Project Title:** Selective White Blood Cell Classification Using Multi-Focus Microscopy Images

**Team Members:**
1. Rejuyan Hossain Shawon
2. Syed Rahman 
3. Mohammed Zaid (commit)

**Requirements**
Reproducing Results

Download multi-focus-wbc-dataset.zip using the link provided in data/README.md.
Download data/data_split.csv.
Upload both files to Google Drive.
Open the notebooks in Google Colab and connect to Google Drive.
Run all cells using Runtime → Run all and save the results.

### Final notebook entry points

Use the notebooks for the model or analysis you want to reproduce. The earlier baseline and CNN notebooks use Colab. The executed DINOv2 and ResNet originals include Kaggle inputs or notebook-specific setup cells. Follow the linked notebook's setup and use the saved split.

| Stage | Notebook |
|---|---|
| Non-deep baseline and SHAP | [Gradient boosting](notebooks/01-mz-gradient-boosting.ipynb) |
| Simple neural baseline | [Larger CNN v1, single focus](notebooks/02-mz-larger-cnn-single-focus.ipynb) |
| Scratch CNN comparison | [Larger CNN v2, ten focus](notebooks/03-mz-larger-cnn-multi-focus.ipynb) |
| Pretrained 3D CNN | [R(2+1)D-18](notebooks/06-sr-mz-r2plus1d18-multi-focus.ipynb) |
| Interpretability | Larger CNN notebooks above include Grad-CAM and occlusion. For R(2+1)D-18, see the [executed linear probes](notebooks/18-mz-r2plus1d18-linear-probes.ipynb) and [optional Grad-CAM and occlusion notebook](notebooks/19-mz-r2plus1d18-validation-interpretability.ipynb). The optional notebook needs all requested best checkpoints. |
| Pretrained transformers | [DINOv2 single focus](notebooks/09-rhs-dinov2-single-pretrained.ipynb), [ten focus, seed 42](notebooks/11-rhs-dinov2-multi-pretrained-v2.ipynb), and [ten focus, seed 43](notebooks/11-rhs-dinov2-multi-pretrained-v2-seed43.ipynb) |
| Pretrained 2D CNNs | [ResNet-34 single focus](notebooks/12-rhs-resnet34-single-focus.ipynb), [ten focus, seed 42](notebooks/13-rhs-resnet34-multi-focus.ipynb), [ten focus, seeds 43 and 44](notebooks/13-rhs-resnet34-multi-focus-seeds43-44.ipynb), and [three-seed analysis](notebooks/17-rhs-resnet34-multiseed-analysis.ipynb) |
| Ablation | [DINOv2 focal-plane ablations](notebooks/14-rhs-dinov2-ablation-study.ipynb) |
| External validation | [Bodzas zero-shot evaluation](notebooks/16-sr-dinov2-bodzas-external.ipynb) and [six- and eight-class sensitivity analysis](notebooks/15-rhs-dinov2-external-validation-6class-8class.ipynb) |

The [DINOv2 continuation notebook](notebooks/11-rhs-dinov2-multi-pretrained-v2-seeds43-44.ipynb) is a training entry point for the remaining runs. The executed notebooks in the table supply the saved results currently in Git. Files beginning with (OLD) are historical experiments kept for provenance.

The final Larger CNN notebooks evaluate 3,657 Park test cells. Run the single-focus notebook first for the paired comparison. The earlier internal-audit runs are archived under (OLD). Each v2 comparison uses its matching v1 run directory. Package commands and environment notes are in [reproducibility](docs/reproducibility.md). See [methodology](docs/methodology.md), [recorded metrics](experiments/results.csv), [figures](reports/figures/index.csv), [responsible AI](docs/responsible-ai.md), the [interpretability plan](docs/interpretability_plan.md) and the [AI usage log](docs/ai-usage.md).

## Project Organization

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

