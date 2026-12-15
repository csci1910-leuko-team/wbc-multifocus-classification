# Reproduction from a checkout

## Final report and saved evidence

Run the standard-library audit from the repository root.

~~~sh
python -m leuko.report_metrics --check
~~~

It rebuilds all six rows of Table 3 from saved per-seed CSVs and notebook output. For full training, use the [ordered notebook instructions](../README.md#setup-and-reproduce-the-main-results).

Start the ten-focus Larger CNN after the single-focus run, with both writing to the same Drive results root. For DINOv2 and ResNet-34, run the seed-specific notebooks before the aggregation notebooks and set the analysis input paths to the three saved run directories. Focal ablation and external inference require the matching checkpoints in the [model inventory](../models/README.md). Notebook 7.1 records an interrupted dataset download followed by completed evaluation outputs. Configure the dataset access and checkpoint paths before attempting a fresh run.

## Historical package pipeline

Install from the repository root with python -m pip install -r requirements.txt. Use an editable checkout so the package can locate experiments/configs and data/data_split.csv. On Colab, mount Drive, change into the checkout, select a GPU for CNNs and pass the mounted file paths. The archived notebooks also retain their Colab entry points. Copy the Park ZIP to fast local storage. Allow roughly 10 GB of disk for the multi-focus cache and ZIP, plus output space.

Boosting dependency pins match its archived install cell. CNN PyTorch and OpenCV pins are local component-test versions. Exact historical GPU environments require the Drive run settings and any original environment export the team retained. The package creates a unique output directory under runs/MODEL/ and writes COMPLETE after all stages succeed. Use --output-root on mounted Drive for persistent runs. The optional --check verifies configuration and the split without training.

## Commands

Place the ZIP at data/raw/multi-focus-wbc-dataset.zip or append --dataset with its path.

~~~sh
python -m leuko.pipeline --model gradient_boosting --check
python -m pytest -q
python -m leuko.pipeline --model gradient_boosting
python -m leuko.pipeline --model small_cnn_v1
python -m leuko.pipeline --model small_cnn_v2 --reference-run "path/to/small-v1-run"
python -m leuko.pipeline --model larger_cnn_v1
python -m leuko.pipeline --model larger_cnn_v2 --reference-run "path/to/larger-v1-run"
~~~

The two v2 comparisons require the corresponding complete v1 artifacts listed in [the inventory](../models/README.md). The package commands above reproduce the original validation and audit workflow. Use the [final test notebook](../notebooks/1-mz-gradient-boosting.ipynb) for the held-out gradient boosting metrics and test SHAP plots. The numbered Larger CNN test notebooks generate held-out metrics and test Grad-CAM. The [original gradient boosting notebook](<../notebooks/(OLD) 1-mz-gradient-boosting.ipynb>) preserves its validation results.

For a future finalized experiment, preserve the executed notebook and record its split, labels, seeds, input contract and artifacts. Add the config, model factory and pipeline dispatch together, then add shape, metric and saved-prediction checks before including results.

## Colab verification still pending

In a fresh GPU runtime, install the requirements from the checkout, restart the runtime if Colab asks, and verify CUDA availability with torch.cuda.is_available(). Run the split preflight first. With the original checkpoints and CSVs, compare ordered cell IDs, class order, per-seed logits or predictions, audit metrics, and v1/v2 paired reports. A fresh end-to-end training run for any model is a separate verification step. GPU results can vary across software and hardware versions.

## Reuse the CNN validation population

The CNN pipeline reads [data/validation_split.csv](../data/validation_split.csv) by default and verifies its checksum and cell-to-slide mapping during preflight. A mounted copy in Colab can be supplied with --validation-split. Run python -m leuko.pipeline --model larger_cnn_v2 --check to validate the split without a dataset ZIP or a GPU. The original executed notebooks preserve their historical split code.

For new DINOv2 and 3D CNN loaders, call leuko.dataset.load_validation_rows(rows) with the records from data/data_split.csv in the same order as the cell table being indexed. It returns development and audit row indices in that order. Apply each cell's role to every focal plane. Use development for selection and calibration and score the frozen audit population after those choices are fixed.
