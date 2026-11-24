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
Download the Park dataset ZIP avaiable data folder titled "multi-focus-wbc-dataset.zip" and download "data_split.csv" in references folder. Upload both files to Google Drive and give access to drive, run the notebooks in Colab, and save the outputs. For the 10 plane comparison, run Larger CNN v1 first so v2 can load its saved reference results. The order of our notebooks is Gradient boosting -> Small CNN v1 -> Small CNN v2 -> Large CNN v1 -> Large CNN V2
Our requirements.txt also lists the Python dependencies used by the gradient boosting and CNN notebooks


## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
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
├── setup.cfg          <- Configuration file for flake8
│
└── leuko   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes leuko a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

