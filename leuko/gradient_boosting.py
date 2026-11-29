from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from leuko.dataset import index_main_dataset
from leuko.features import FEATURES, features


def save_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def prepare(args, archive):
    paths, labels_member, slides_member = index_main_dataset(archive)

    def read_archive_csv(member):
        with (
            archive.open(member) as raw,
            io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as file,
        ):
            return list(csv.DictReader(file))

    with args.split.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    park_labels = {int(r["img_num"]): r["label"] for r in read_archive_csv(labels_member)}
    park_slides = {int(r["img_num"]): r["slide_num"] for r in read_archive_csv(slides_member)}
    for row in rows:
        key = int(row["img_num"])
        if park_labels.get(key) != row["label"] or park_slides.get(key) != row["slide_num"]:
            raise ValueError(f"Shared split metadata disagrees with Park CSVs for cell {key}")
    ids = np.array([int(row["img_num"]) for row in rows])
    labels = np.array([row["label"] for row in rows])
    slides = np.array([row["slide_num"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    if len(set(ids)) != len(ids) or set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected unique cell IDs and train/val/test partitions")
    for split in ("train", "val", "test"):
        subset = splits == split
        if set(slides[subset]) & set(slides[~subset]):
            raise ValueError(f"Slide leakage across {split}")
    missing = set(ids) - paths.keys()
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} plane-0 images missing, e.g. {sorted(missing)[:8]}"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Extracting features for {len(ids)} cells", flush=True)
    for split in ("train", "val", "test"):
        keep = splits == split
        with ThreadPoolExecutor(max_workers=8) as workers:
            matrix = np.asarray(
                list(
                    workers.map(
                        lambda member: features(archive.read(member)),
                        (paths[key] for key in ids[keep]),
                    )
                )
            )
        np.savez_compressed(
            args.output / f"features_{split}.npz",
            X=matrix,
            y=labels[keep],
            img_num=ids[keep],
            slide_num=slides[keep],
            feature_names=FEATURES,
        )
        print(f"Saved {split} features for {keep.sum()} cells", flush=True)
    return paths


def train_and_explain(args, paths, train, val, archive):
    import joblib
    import matplotlib.pyplot as plt
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        classification_report,
        f1_score,
    )

    x_train, y_train = train["X"], train["y"]
    x_val, y_val, val_ids = val["X"], val["y"], val["img_num"]
    results = []
    for seed in args.seeds:
        model = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            max_leaf_nodes=args.max_leaf_nodes,
            learning_rate=args.learning_rate,
            random_state=seed,
        )
        model.fit(x_train, y_train)
        predictions = model.predict(x_val)
        probabilities = model.predict_proba(x_val)
        row = {
            "seed": seed,
            "accuracy": accuracy_score(y_val, predictions),
            "macro_f1": f1_score(y_val, predictions, average="macro", zero_division=0),
            "iterations": model.n_iter_,
        }
        results.append(row)
        print(row, flush=True)
        joblib.dump(model, args.output / f"model_{seed}.joblib")
        save_csv(
            args.output / f"validation_predictions_{seed}.csv",
            ["img_num", "slide_num", "true", "predicted"] + list(model.classes_),
            (
                [key, slide, true, pred, *prob]
                for key, slide, true, pred, prob in zip(
                    val_ids, val["slide_num"], y_val, predictions, probabilities
                )
            ),
        )
        if seed == args.seeds[0]:
            (args.output / "validation_classification_report.json").write_text(
                json.dumps(
                    classification_report(y_val, predictions, zero_division=0, output_dict=True),
                    indent=2,
                )
            )
            fig, ax = plt.subplots(figsize=(12, 10))
            ConfusionMatrixDisplay.from_predictions(
                y_val, predictions, ax=ax, xticks_rotation=90, colorbar=False
            )
            fig.savefig(args.output / "validation_confusion.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    save_csv(args.output / "validation_metrics.csv", results[0], (row.values() for row in results))
    model = joblib.load(args.output / f"model_{args.seeds[0]}.joblib")
    explain(args, model, x_train, x_val, y_val, val_ids, paths, archive)


def explain(args, model, x_train, x_val, y_val, val_ids, paths, archive):
    import matplotlib.pyplot as plt
    import shap

    rng = np.random.default_rng(42)
    background = rng.choice(len(x_train), size=min(16, len(x_train)), replace=False)
    sample = rng.choice(len(x_val), size=min(args.shap_sample, len(x_val)), replace=False)
    probabilities = model.predict_proba(x_val)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    wrong = predicted != y_val
    examples = np.flatnonzero(wrong)[np.argsort(-probabilities.max(axis=1)[wrong])][:4]
    indices = np.union1d(sample, examples)
    explainer = shap.PermutationExplainer(
        model.predict_proba, x_train[background], feature_names=FEATURES, seed=42
    )
    print(f"Computing SHAP for {len(indices)} validation cells", flush=True)
    result = explainer(x_val[indices], max_evals=(2 * len(FEATURES) + 1) * 8, silent=True)
    values = result.values
    if not np.allclose(result.base_values + values.sum(axis=1), probabilities[indices]):
        raise RuntimeError("SHAP additivity check failed")
    np.savez_compressed(
        args.output / "validation_shap.npz",
        values=values,
        base_values=result.base_values,
        X=x_val[indices],
        img_num=val_ids[indices],
        y=y_val[indices],
        predicted=predicted[indices],
        classes=model.classes_,
        background=x_train[background],
        random_sample=np.isin(indices, sample),
        feature_names=FEATURES,
    )
    pred_cols = probabilities[indices].argmax(axis=1)
    selected = values[np.arange(len(indices)), :, pred_cols]
    summary = []
    for label, group in [("correct", ~wrong[indices]), ("incorrect", wrong[indices])]:
        keep = np.isin(indices, sample) & group
        if not keep.any():
            continue
        means = np.abs(selected[keep]).mean(axis=0)
        top = np.argsort(means)[-12:]
        summary.extend((label, keep.sum(), FEATURES[i], means[i]) for i in np.argsort(-means))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(np.array(FEATURES)[top], means[top])
        ax.set(
            xlabel="Mean absolute SHAP (predicted-class probability)",
            title=f"{label.title()} validation predictions (n={keep.sum()})",
        )
        fig.savefig(args.output / f"shap_{label}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    save_csv(args.output / "shap_summary.csv", ["group", "n", "feature", "mean_abs_shap"], summary)
    details = []
    for index in examples:
        position = np.searchsorted(indices, index)
        contribution = selected[position]
        top = np.argsort(np.abs(contribution))[-10:]
        key = val_ids[index]
        fig, (image_ax, ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        with Image.open(io.BytesIO(archive.read(paths[key]))) as image:
            image_ax.imshow(ImageOps.exif_transpose(image))
        image_ax.axis("off")
        ax.barh(
            np.array(FEATURES)[top],
            contribution[top],
            color=np.where(contribution[top] > 0, "#b33a3a", "#235789"),
        )
        ax.set_xlabel("SHAP contribution to predicted probability")
        baseline = result.base_values[position, pred_cols[position]]
        fig.suptitle(
            f"Cell {key} | True {y_val[index]} | Predicted {predicted[index]} "
            f"({probabilities[index].max():.1%}, background {baseline:.1%})"
        )
        fig.savefig(args.output / f"shap_error_{key}.png", dpi=150)
        plt.close(fig)
        details.extend(
            (
                key,
                y_val[index],
                predicted[index],
                probabilities[index].max(),
                baseline,
                FEATURES[i],
                contribution[i],
            )
            for i in top[::-1]
        )
    save_csv(
        args.output / "shap_errors.csv",
        [
            "img_num",
            "true",
            "predicted",
            "probability",
            "background_probability",
            "feature",
            "shap",
        ],
        details,
    )


def run(config, archive_path, split, output):
    from threadpoolctl import threadpool_limits

    args = SimpleNamespace(split=split, output=output, **config)
    with ZipFile(archive_path) as archive:
        paths = prepare(args, archive)
        with (
            threadpool_limits(limits=4),
            np.load(output / "features_train.npz") as train,
            np.load(output / "features_val.npz") as val,
        ):
            train_and_explain(args, paths, train, val, archive)
