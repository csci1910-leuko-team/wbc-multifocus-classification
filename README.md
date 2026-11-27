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
Run the completed notebooks in order:

1. [01-mz-gradient-boosting](notebooks/01-mz-gradient-boosting.ipynb)
2. [02-mz-small-cnn-v1](notebooks/02-mz-small-cnn-v1.ipynb)
3. [03-mz-small-cnn-v2](notebooks/03-mz-small-cnn-v2.ipynb)
4. [04-mz-larger-cnn-single-focus](notebooks/04-mz-larger-cnn-single-focus.ipynb)
5. [05-mz-larger-cnn-multi-focus](notebooks/05-mz-larger-cnn-multi-focus.ipynb)

Each v2 comparison uses its matching v1 run directory. Package commands and environment notes are in [reproducibility](docs/reproducibility.md). See [methodology](docs/methodology.md), [recorded metrics](experiments/results.csv), [figures](reports/figures/index.csv) and [responsible AI](docs/responsible-ai.md).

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

