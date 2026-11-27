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
2. Upload the ZIP directly to Google Drive when using Colab 
3. Download and Upload `data/data_split.csv` into Google drive for the fixed split.
4. Run the Colab notebooks in the order listed in the [root README](../README.md). See the [package reproduction commands](../docs/reproducibility.md) for local paths and v1 reference folders.

## Fixed train/validation/test split

The committed `data_split.csv` contains one row per cell with columns `img_num`, `label`, `slide_num`, and `split`. The split values are `train`, `val`, and `test`.

| Split | Cells | Microscope slides | Percentage of cells |
| --- | ---: | ---: | ---: |
| Train | 18,041 | 143 | 70.00% |
| Validation | 4,075 | 40 | 15.81% |
| Test | 3,657 | 31 | 14.19% |
| Total | 25,773 | 214 | 100% |

All ten focal images of a cell remain in the same partition. The split is grouped by microscope slide; no slide occurs in more than one partition. Patient-level disjointness has not been established. Use training data for fitting, validation data for development and confidence calibration, and reserve the test partition for final evaluation. Do not regenerate the split between experiments.

The original archive also includes a separate `validation/` directory with six broader categories. This is not our fixed validation partition and is excluded from the main 18-class experiments.

## External dataset

- Source: Bodzas, Kodytek and Zidek (2023), *A high-resolution large-scale dataset of pathological and normal white blood cells*.
- Dataset: https://doi.org/10.6084/m9.figshare.22680517.v1
- Paper: https://doi.org/10.1038/s41597-023-02378-7
- Size: 16,027 single-cell images across nine categories; download size and dataset-specific license should be confirmed on the Figshare record before redistribution.
- Download separately from Figshare and extract locally into `data/external/`.

This independent dataset from the Czech Republic provides a different imaging source and is reserved for external evaluation, not training, model selection, or confidence calibration. Evaluate compatible single-image models using a predefined shared-label mapping (including merging myeloblast and lymphoblast labels into blast where appropriate). Report coverage, accepted error, and missed-blast fraction using thresholds fixed on the primary validation data. The external evaluation and final label mapping are pending at the checkpoint; the ten-plane model cannot be directly evaluated using single-plane images without changing its input protocol.

## Frozen CNN validation roles

[validation_split.csv](validation_split.csv) contains the img_num, slide_num and role of each of the 4,075 validation cells in data_split.csv. Replaying the split code from each of the four executed CNN notebooks on the canonical cell table yielded identical ordered records. The original code grouped validation cells by integer slide number using GroupShuffleSplit (one split, test_size=0.5, random_state=2026). All four saved notebook outputs report the same counts and parent-split SHA-256 (d4bc6d64895d8678905e6d5d8b906cdd4faa5ce8ec1f82c6e0fa16cac57ca131). The original Drive role exports remain outstanding for a separate artifact comparison.

Development contains 2,178 cells on 20 slides for checkpoint selection, calibration and threshold selection. Audit contains 1,897 cells on 20 other slides for internal evaluation. Cells and slides occur in only one role. Gradient boosting reports the full 4,075-cell validation population.
