# Data

## Primary dataset: Multi-Focus WBC

- Source: Park et al. (2024), *A large multi-focus dataset for white blood cell classification*.
- Dataset: https://doi.org/10.6084/m9.figshare.26781052.v1
- Paper: https://doi.org/10.1038/s41597-024-03938-1
- Dataset license: CC0 1.0 Universal (https://creativecommons.org/publicdomain/zero/1.0/).
- Size: approximately 2.17 GB compressed (team copy); 25,773 cells, 257,730 JPEG images, 214 slides, 72 patients, and 18 classes in the main dataset.
- Each cell has ten 200 x 200 RGB focal images, indexed 0 through 9.

## Download and setup

1. Download the ZIP from the [original Figshare dataset](https://doi.org/10.6084/m9.figshare.26781052.v1) or the [team Google Drive copy](https://drive.google.com/file/d/1-mlH2OeYtZrbq4RzWUgzDmsyQvRndAbV/view?usp=sharing).
2. Extract the archive locally under `data/raw/`, or upload the ZIP to Google Drive when using Colab.
3. Locate the main dataset directory containing `labels.csv`, `slide_number.csv`, and JPEG images such as `0_0.jpg` through `0_9.jpg`. Set the dataset path in the experiment notebook to this location (or its ZIP path, depending on the notebook).
4. Use the committed `data/data_split.csv` for the fixed split. Follow the root README and notebook setup cells for installation and execution.

The raw images and ZIP archives are stored outside Git. Do not commit them to the repository.

## Fixed train/validation/test split

The committed `data_split.csv` contains one row per cell with columns `img_num`, `label`, `slide_num`, and `split`. The split values are `train`, `val`, and `test`.

| Split | Cells | Microscope slides | Percentage of cells |
| --- | ---: | ---: | ---: |
| Train | 18,041 | 143 | 70.00% |
| Validation | 4,075 | 40 | 15.81% |
| Test | 3,657 | 31 | 14.19% |
| Total | 25,773 | 214 | 100% |

All ten focal images of a cell remain in the same partition. The split is grouped by microscope slide; no slide occurs in more than one partition. Patient-level disjointness has not been established. Use training data for fitting, validation data for development and confidence calibration, and reserve the test partition for final evaluation. Do not regenerate the split between experiments. Any internal development subdivisions must remain within the development data and be documented in the notebooks.

The original archive also includes a separate `validation/` directory with six broader categories. This is not our fixed validation partition and is excluded from the main 18-class experiments.

## Held-out distribution-shift setting

- Source: Bodzas, Kodytek and Zidek (2023), *A high-resolution large-scale dataset of pathological and normal white blood cells*.
- Dataset: https://doi.org/10.6084/m9.figshare.22680517.v1
- Paper: https://doi.org/10.1038/s41597-023-02378-7
- Size: 16,027 single-cell images across nine categories; download size and dataset-specific license should be confirmed on the Figshare record before redistribution.
- Download separately from Figshare and extract locally into `data/external/`.

This independent dataset from the Czech Republic provides a different imaging source and is reserved for external evaluation, not training, model selection, or confidence calibration. Evaluate compatible single-image models using a predefined shared-label mapping (including merging myeloblast and lymphoblast labels into blast where appropriate). Report coverage, accepted error, and missed-blast fraction using thresholds fixed on the primary validation data. The external evaluation and final label mapping are pending at the checkpoint; the ten-plane model cannot be directly evaluated using single-plane images without changing its input protocol.
