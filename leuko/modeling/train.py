from collections import Counter
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from leuko.dataset import VALIDATION_SPLIT, prepare_cnn_data, split_digests
from leuko.modeling.architectures import large_cnn, small_cnn
from leuko.modeling.comparison import compare
from leuko.modeling.predict import fit_temperature, macro, risk_curve, threshold_for_coverage
from leuko.plots import gradcam as large_gradcam
from leuko.plots import occlude, regions, small_gradcam


def run(
    config,
    dataset_zip,
    split_path,
    OUTPUT,
    cache_folder,
    v1_run=None,
    validation_split=VALIDATION_SPLIT,
):
    SIZE = config["size"]
    PLANES = config["planes"]
    IN_CHANNELS = 3 * PLANES
    small = config["model"].startswith("small")
    VERSION = config["model"][-2:]
    COLOR_JITTER = False
    RATIONALE = config["model"]
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EPOCHS, BATCH, SEEDS = config["epochs"], config["batch_size"], config["seeds"]
    REVIEW_FRACTION = config["review_fraction"]
    V1_RUN_ID = v1_run.name if v1_run else None
    if VERSION == "v2" and small:
        required = [
            "development_interpretability.json",
            "audit_metrics.csv",
            "validation_roles.csv",
            "run_settings.json",
            "development_occlusion.csv",
            "development_logits_42.csv",
        ]
        required += [f"audit_predictions_{seed}.csv" for seed in (42, 43, 44)]
        missing = [name for name in required if not (v1_run / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing v1 artifacts in {v1_run}: {missing}")

        settings = json.loads((v1_run / "run_settings.json").read_text())
        if (
            settings["split_sha256"] not in split_digests(split_path)
            or settings["size"] != 96
            or settings["color_jitter"]
            or settings["seeds"] != [42, 43, 44]
            or settings["epochs"] != 12
        ):
            raise ValueError(
                "Reference must be the same-split 96-pixel, no-jitter v1 run with matching seeds and epochs."
            )

    if VERSION == "v2" and not small:
        required = ["run_settings.json", "validation_roles.csv", "audit_metrics.csv"]
        required += [
            name
            for seed in SEEDS
            for name in (
                f"audit_predictions_{seed}.csv",
                f"risk_coverage_{seed}_temperature_scaled.csv",
            )
        ]
        missing = [name for name in required if not (v1_run / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing single-plane v1 files in {v1_run}: {missing}")
        reference = json.loads((v1_run / "run_settings.json").read_text())
        if (
            reference["split_sha256"] not in split_digests(split_path)
            or reference["seeds"] != SEEDS
            or reference["epochs"] != EPOCHS
            or reference["size"] != SIZE
            or reference["color_jitter"]
            or reference["architecture"] != "four-stage residual 2D CNN"
        ):
            raise ValueError(
                "V1 must match the shared split, architecture, seeds, epochs and resize settings."
            )

    (
        ids,
        slides,
        labels,
        targets,
        classes,
        train_rows,
        dev_rows,
        audit_rows,
        pixels,
        row_to_pixel,
        split_digest,
    ) = prepare_cnn_data(config, dataset_zip, split_path, OUTPUT, cache_folder, validation_split)
    BLAST = classes.tolist().index("blast")

    def make_model():
        return small_cnn(len(classes)) if small else large_cnn(len(classes), IN_CHANNELS)

    gradcam = small_gradcam if small else large_gradcam

    def write_csv(name, fields, rows_to_write):
        with (OUTPUT / name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            w.writerows(rows_to_write)

    class FocusStackDataset(torch.utils.data.Dataset):
        def __init__(self, group):
            self.rows = group

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            image = torch.from_numpy(pixels[row_to_pixel[row]].copy()).permute(2, 0, 1)
            return image, int(targets[row])

    def loader(group, shuffle=False, seed=42):
        return DataLoader(
            FocusStackDataset(group),
            batch_size=BATCH,
            shuffle=shuffle,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed),
            pin_memory=DEVICE.type == "cuda",
        )

    def input_tensor(x):
        return x.to(DEVICE, dtype=torch.float32, non_blocking=True) / 255

    @torch.inference_mode()
    def predict(model, batches):
        model.eval()
        return torch.cat([model(input_tensor(x)).cpu() for x, _ in batches])

    def fit(seed):
        torch.manual_seed(seed)
        if DEVICE.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model = make_model().to(DEVICE)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        development = loader(dev_rows)
        batches = loader(train_rows, True, seed)
        best_f1 = -1
        history = []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            loss_sum = 0
            for x, y in batches:
                x = input_tensor(x)
                y = y.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(y)
            pred = predict(model, development).argmax(1).numpy()
            score = macro(targets[dev_rows], pred)
            history.append((seed, epoch, loss_sum / len(train_rows), score))
            if score > best_f1:
                best_f1 = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        torch.save(
            {
                "state_dict": best_state,
                "classes": classes.tolist(),
                "size": SIZE,
                "input_channels": IN_CHANNELS,
                "focus_planes": list(range(PLANES)),
                "seed": seed,
                "epoch": best_epoch,
            },
            OUTPUT / f"model_{seed}.pt",
        )
        print(f"Seed {seed} | selected epoch {best_epoch} | development macro-F1 {best_f1:.3f}")
        return model, history

    def evaluate(model, seed):
        dev_logits = predict(model, loader(dev_rows))
        audit_logits = predict(model, loader(audit_rows))
        y = targets[audit_rows]
        pred = audit_logits.argmax(1).numpy()
        correct = y == pred
        temp = fit_temperature(dev_logits, targets[dev_rows])
        metrics = []
        write_csv(
            f"development_logits_{seed}.csv",
            ["img_num", "slide_num", "true", *[f"logit_{c}" for c in classes]],
            (
                [ids[i], slides[i], labels[i], *logits]
                for i, logits in zip(dev_rows, dev_logits.tolist())
            ),
        )
        write_csv(
            f"audit_predictions_{seed}.csv",
            ["img_num", "slide_num", "true", "predicted", *[f"logit_{c}" for c in classes]],
            (
                [ids[i], slides[i], classes[t], classes[p], *logits]
                for i, t, p, logits in zip(audit_rows, y, pred, audit_logits.tolist())
            ),
        )
        fig, (ax, cal) = plt.subplots(1, 2, figsize=(11, 4))
        for method, t in [("raw", 1.0), ("temperature_scaled", temp)]:
            dev_scores = (dev_logits / t).softmax(1).amax(1).numpy()
            p = (audit_logits / t).softmax(1).numpy()
            scores = p.max(1)
            cutoff = threshold_for_coverage(dev_scores, REVIEW_FRACTION)
            accepted = scores >= cutoff
            blast = y == BLAST
            missed = blast & (pred != BLAST) & accepted
            cov, risk = risk_curve(scores, correct)
            write_csv(f"risk_coverage_{seed}_{method}.csv", ["coverage", "risk"], zip(cov, risk))
            ax.plot(cov, risk, label=method)
            bin_id = np.minimum((scores * 10).astype(int), 9)
            occupied = [bin_id == i for i in range(10) if (bin_id == i).any()]
            points = [(scores[m].mean(), correct[m].mean(), m.sum()) for m in occupied]
            ece = sum(n * abs(conf - acc) for conf, acc, n in points) / len(y)
            cal.plot([p[0] for p in points], [p[1] for p in points], "o-", label=method)
            metrics.append(
                (
                    seed,
                    method,
                    t,
                    cutoff,
                    accuracy_score(y, pred),
                    macro(y, pred),
                    F.cross_entropy(audit_logits / t, torch.as_tensor(y)).item(),
                    ece,
                    accepted.mean(),
                    (~correct[accepted]).mean() if accepted.any() else np.nan,
                    int(blast.sum()),
                    int(missed.sum()),
                    missed.sum() / blast.sum() if blast.any() else np.nan,
                )
            )
        ax.set(
            xlabel="Fraction of cells accepted",
            ylabel="Error among accepted cells",
            title="Risk-coverage",
        )
        cal.plot([0, 1], [0, 1], "--", color="gray")
        cal.set(
            xlabel="Mean confidence", ylabel="Observed accuracy", title="Top-label reliability"
        )
        for a in (ax, cal):
            a.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT / f"confidence_{seed}.png", dpi=150)
        plt.close(fig)
        if seed == SEEDS[0]:
            report = classification_report(
                y,
                pred,
                labels=np.arange(len(classes)),
                target_names=classes,
                output_dict=True,
                zero_division=0,
            )
            (OUTPUT / "audit_classification_report.json").write_text(json.dumps(report, indent=2))
            matrix = confusion_matrix(y, pred, labels=np.arange(len(classes)))
            wrong = matrix.copy()
            np.fill_diagonal(wrong, 0)
            pairs = sorted(
                ((wrong[i, j], classes[i], classes[j]) for i, j in zip(*np.nonzero(wrong))),
                reverse=True,
            )
            write_csv(
                "common_audit_errors.csv",
                ["true", "predicted", "count"],
                [(a, b, n) for n, a, b in pairs],
            )
            print("Most common audit errors:", pairs[:6])
            fig, ax = plt.subplots(figsize=(12, 10))
            ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
                ax=ax, xticks_rotation=90, colorbar=False, values_format="d"
            )
            fig.tight_layout()
            fig.savefig(OUTPUT / "audit_confusion.png", dpi=150)
            plt.close(fig)
            if np.unique(y == BLAST).size == 2:
                score = audit_logits.softmax(1).numpy()[:, BLAST]
                pr, re, _ = precision_recall_curve(y == BLAST, score)
                write_csv("blast_precision_recall.csv", ["recall", "precision"], zip(re, pr))
                fig, ax = plt.subplots()
                ax.plot(re, pr)
                ax.set(
                    xlabel="Recall",
                    ylabel="Precision",
                    title=f"Blast vs. rest (AP {average_precision_score(y == BLAST, score):.3f})",
                )
                fig.savefig(OUTPUT / "blast_precision_recall.png", dpi=150)
                plt.close(fig)
        return metrics

    parameter_count = sum(p.numel() for p in make_model().parameters())
    print(f"Backbone and classifier parameters: {parameter_count:,}")
    all_metrics, all_history = [], []
    for seed in SEEDS:
        model, history = fit(seed)
        all_history.extend(history)
        all_metrics.extend(evaluate(model, seed))
        if seed == SEEDS[0]:
            explained_model = model
    write_csv(
        "training_history.csv",
        ["seed", "epoch", "train_loss", "development_macro_f1"],
        all_history,
    )
    write_csv(
        "audit_metrics.csv",
        [
            "seed",
            "score",
            "temperature",
            "cutoff",
            "accuracy",
            "macro_f1",
            "nll",
            "ece",
            "coverage",
            "accepted_error",
            "true_blasts",
            "accepted_missed_blasts",
            "accepted_missed_blast_fraction",
        ],
        all_metrics,
    )
    for j, name in [
        (4, "accuracy"),
        (5, "macro-F1"),
        (6, "NLL"),
        (7, "ECE"),
        (8, "coverage"),
        (9, "accepted error"),
        (12, "accepted missed blast fraction"),
    ]:
        for method in ("raw", "temperature_scaled"):
            values = np.array([r[j] for r in all_metrics if r[1] == method])
            print(f"{method} {name}: {values.mean():.4f} +/- {values.std(ddof=1):.4f}")

    REGIONS = ("nucleus", "cytoplasm", "background")

    def interpret(model):
        rng = np.random.default_rng(42)
        dev_logits = predict(model, loader(dev_rows))
        predicted = dev_logits.argmax(1).numpy()
        y = targets[dev_rows]
        errors = Counter((classes[t], classes[p]) for t, p in zip(y, predicted) if t != p)
        write_csv(
            "common_development_errors.csv",
            ["true", "predicted", "count"],
            ((a, b, count) for (a, b), count in errors.most_common()),
        )
        print("Most common development errors:", errors.most_common(6))
        # Uniform random sampling within correctness groups, report mask exclusions.
        groups = [
            rng.permutation(np.flatnonzero(predicted == y))[:96],
            rng.permutation(np.flatnonzero(predicted != y))[:96],
        ]
        torch.manual_seed(107)
        random_model = make_model().to(DEVICE).eval()
        details, quality, examples = [], [], {"correct": [], "incorrect": []}
        for j in np.concatenate(groups):
            row = dev_rows[j]
            stack = pixels[row_to_pixel[row]]
            rgb = stack[:, :, :3].copy()
            masks, ok = regions(rgb)
            label = "correct" if predicted[j] == y[j] else "incorrect"
            quality.append((int(ids[row]), label, int(ok), *[float(m.mean()) for m in masks]))
            if not ok:
                continue
            x = input_tensor(torch.from_numpy(stack.copy()).permute(2, 0, 1)[None])
            cls = int(predicted[j])
            cam = gradcam(model, x, cls)
            null = gradcam(random_model, x, cls)
            corr = (
                np.corrcoef(cam.ravel(), null.ravel())[0, 1]
                if cam.std() > 0 and null.std() > 0
                else np.nan
            )
            k, drops, flips = occlude(model, x, masks, cam, cls, rng)
            energy = (masks * cam).sum((1, 2))
            density = energy / max(cam.sum(), 1e-12) / masks.mean((1, 2))
            details.append(
                (
                    ids[row],
                    slides[row],
                    classes[y[j]],
                    classes[cls],
                    label,
                    k,
                    corr,
                    *density,
                    *drops,
                    *[int(v) for v in flips],
                )
            )
            if len(examples[label]) < 4:
                examples[label].append(
                    (ids[row], rgb, masks, cam, null, classes[y[j]], classes[cls])
                )
        fields = [
            "img_num",
            "slide_num",
            "true",
            "predicted",
            "outcome",
            "pixels_occluded",
            "random_cam_correlation",
        ]
        fields += [f"cam_enrichment_{r}" for r in REGIONS]
        fields += [f"drop_{r}" for r in (*REGIONS, "cam", "random")]
        fields += [f"flip_{r}" for r in (*REGIONS, "cam", "random")]
        write_csv("development_occlusion.csv", fields, details)
        write_csv(
            "development_mask_quality.csv",
            ["img_num", "outcome", "passes", "nucleus_area", "cytoplasm_area", "background_area"],
            quality,
        )
        # Summarize recurring mistakes in the sampled, usable masks without pooling distinct errors.
        by_pair = {}
        for r in details:
            if r[4] == "incorrect":
                by_pair.setdefault((r[2], r[3]), []).append(r)
        write_csv(
            "development_attributions_by_error.csv",
            [
                "true",
                "predicted",
                "errors_in_development",
                "n_explained",
                "nucleus_cam_enrichment",
                "cytoplasm_cam_enrichment",
                "background_cam_enrichment",
                "mean_nucleus_drop",
                "mean_cytoplasm_drop",
                "mean_background_drop",
            ],
            (
                (a, b, errors[(a, b)], len(group), *np.mean([r[7:13] for r in group], axis=0))
                for (a, b), group in sorted(by_pair.items(), key=lambda item: -errors[item[0]])
            ),
        )
        for label, images in examples.items():
            if not images:
                continue
            fig, axes = plt.subplots(
                len(images), 4, figsize=(10, 2.5 * len(images)), squeeze=False
            )
            for ax, (key, rgb, masks, cam, null, true, pred) in zip(axes, images):
                ax[0].imshow(rgb)
                ax[0].set_title(f"{key}\n{true} -> {pred}", fontsize=8)
                ax[1].imshow(np.moveaxis(masks.astype(float), 0, -1))
                ax[1].set_title("Proxy mask (R/G/B)")
                for a, c, title in [(ax[2], cam, "Grad-CAM"), (ax[3], null, "Random weights")]:
                    a.imshow(rgb)
                    a.imshow(c, cmap="magma", alpha=0.55, vmin=0, vmax=1)
                    a.set_title(title)
                for a in ax:
                    a.axis("off")
            fig.tight_layout()
            fig.savefig(OUTPUT / f"development_gradcam_{label}.png", dpi=150)
            plt.close(fig)
        mapped = [dict(zip(fields, row)) for row in details]
        summary = {
            "split_sha256": split_digest,
            "seed": SEEDS[0],
            "sample_requested": sum(map(len, groups)),
            "mask_passed": len(mapped),
            "groups": {},
        }
        summary["mask_passed_by_group"] = {
            g: sum(r[1] == g and r[2] for r in quality) for g in examples
        }
        for label in examples:
            subset = [r for r in mapped if r["outcome"] == label]
            if subset:
                summary["groups"][label] = {
                    "n": len(subset),
                    **{
                        name: float(np.mean([r[name] for r in subset]))
                        for name in fields
                        if name.startswith(("drop_", "flip_", "cam_enrichment_"))
                    },
                }
                valid = [
                    r["random_cam_correlation"]
                    for r in subset
                    if np.isfinite(r["random_cam_correlation"])
                ]
                summary["groups"][label]["random_cam_median_correlation"] = (
                    float(np.median(valid)) if valid else None
                )
        (OUTPUT / "development_interpretability.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        if mapped:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for label, stats in summary["groups"].items():
                axes[0].plot(
                    REGIONS, [stats[f"cam_enrichment_{r}"] for r in REGIONS], "o-", label=label
                )
                variants = (*REGIONS, "cam", "random")
                axes[1].plot(variants, [stats[f"drop_{r}"] for r in variants], "o-", label=label)
            axes[0].axhline(1, color="gray", linestyle="--")
            axes[0].set(ylabel="CAM mass / region area fraction", title="CAM enrichment")
            axes[1].axhline(0, color="gray", linestyle="--")
            axes[1].set(
                ylabel="Original class probability drop", title="Equal-area blur occlusion"
            )
            for ax in axes:
                ax.legend()
            fig.tight_layout()
            fig.savefig(OUTPUT / "development_region_summary.png", dpi=150)
            plt.close(fig)

    interpret(explained_model)
    if VERSION == "v2":
        compare(
            v1_run, OUTPUT, SEEDS, classes, audit_rows, BLAST, REVIEW_FRACTION, small, write_csv
        )
    import platform

    settings = {
        "version": VERSION,
        "size": SIZE,
        "color_jitter": COLOR_JITTER,
        "architecture": "small CNN" if small else "four-stage residual 2D CNN",
        "parameters": parameter_count,
        "focus_planes": list(range(PLANES)),
        "input_channels": IN_CHANNELS,
        "reference_run": V1_RUN_ID,
        "device": str(DEVICE),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "split_sha256": split_digest,
        "design_rationale": RATIONALE,
    }
    (OUTPUT / "run_settings.json").write_text(json.dumps(settings, indent=2))
