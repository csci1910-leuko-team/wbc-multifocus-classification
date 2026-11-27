import csv

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, classification_report
import torch

from leuko.modeling.predict import risk_curve


def compare(v1_run, OUTPUT, SEEDS, classes, audit_rows, BLAST, REVIEW_FRACTION, small, write_csv):

    def load_metrics(folder):
        with (folder / "audit_metrics.csv").open() as f:
            return {(int(r["seed"]), r["score"]): r for r in csv.DictReader(f)}

    before, after = load_metrics(v1_run), load_metrics(OUTPUT)
    if set(before) != set(after):
        raise ValueError("The v1 and v2 seed sets must match.")
    with (
        (v1_run / "validation_roles.csv").open() as a,
        (OUTPUT / "validation_roles.csv").open() as b,
    ):
        if a.read() != b.read():
            raise ValueError("The v1 and v2 validation subdivisions differ.")
    keys = [
        "accuracy",
        "macro_f1",
        "nll",
        "ece",
        "coverage",
        "accepted_error",
        "accepted_missed_blasts",
        "accepted_missed_blast_fraction",
    ]
    delta = []
    for (seed, method), row in sorted(after.items()):
        for key in keys:
            a, b = float(before[(seed, method)][key]), float(row[key])
            delta.append((seed, method, key, a, b, b - a))
    write_csv(
        "paired_v1_v2_audit.csv", ["seed", "score", "metric", "v1", "v2", "v2_minus_v1"], delta
    )
    for metric in keys:
        ds = np.array([r[-1] for r in delta if r[1] == "temperature_scaled" and r[2] == metric])
        print(f"Temperature-scaled {metric} change: {ds.mean():+.4f} +/- {ds.std(ddof=1):.4f}")

    def rows_from(path):
        with path.open(newline="") as file:
            return list(csv.DictReader(file))

    def probabilities(rows, temperature=1.0):
        logits = np.array(
            [[float(row[f"logit_{c}"]) for c in classes] for row in rows],
            dtype=np.float64 if small else np.float32,
        )
        return torch.from_numpy(logits / temperature).softmax(1).numpy()

    pairs, transitions, per_class, matched, focal_errors = [], [], [], [], []
    for seed in SEEDS:
        left = {row["img_num"]: row for row in rows_from(v1_run / f"audit_predictions_{seed}.csv")}
        right = {
            row["img_num"]: row for row in rows_from(OUTPUT / f"audit_predictions_{seed}.csv")
        }
        if left.keys() != right.keys() or len(left) != len(audit_rows):
            raise ValueError("The two runs must score the same audit cells exactly once.")
        old, new = list(left.values()), [right[key] for key in left]
        if any(
            (a["true"], a["slide_num"]) != (b["true"], b["slide_num"]) for a, b in zip(old, new)
        ):
            raise ValueError("Labels or slides differ for paired audit cells.")
        y = np.array([row["true"] for row in old])
        p1 = np.array([row["predicted"] for row in old])
        p2 = np.array([row["predicted"] for row in new])
        actual = sorted(set(y))
        for label in actual:
            mask = y == label
            pairs.append(
                (
                    seed,
                    label,
                    int(mask.sum()),
                    int((mask & (p1 != y) & (p2 == y)).sum()),
                    int((mask & (p1 == y) & (p2 != y)).sum()),
                )
            )
        for label, a, b in sorted(set(zip(y, p1, p2))):
            if a != b:
                transitions.append(
                    (seed, label, a, b, int(((y == label) & (p1 == a) & (p2 == b)).sum()))
                )
        for ver, guess, records, metrics in [("v1", p1, old, before), ("v2", p2, new, after)]:
            pr = classification_report(y, guess, labels=actual, zero_division=0, output_dict=True)
            for label in actual:
                r = pr[label]
                per_class.append(
                    (
                        seed,
                        ver,
                        label,
                        int(r["support"]),
                        r["precision"],
                        r["recall"],
                        r["f1-score"],
                    )
                )
            focal_errors.append(
                (
                    seed,
                    ver,
                    int((y == "blast").sum()),
                    int(((y == "blast") & (guess == "immature_wbc")).sum()),
                    int((y == "immature_wbc").sum()),
                    int(((y == "immature_wbc") & (guess == "blast")).sum()),
                )
            )
            raw = probabilities(records)
            ap = (
                average_precision_score(y == "blast", raw[:, BLAST])
                if len(set(y == "blast")) == 2
                else np.nan
            )
            for method in ("raw", "temperature_scaled"):
                temp = float(metrics[(seed, method)]["temperature"])
                coverage, risk = risk_curve(probabilities(records, temp).max(1), guess == y)
                nearest = int(np.argmin(np.abs(coverage - (1 - REVIEW_FRACTION))))
                matched.append((seed, ver, method, coverage[nearest], risk[nearest], ap))
    write_csv("paired_cell_changes.csv", ["seed", "true", "support", "fixed", "regressed"], pairs)
    write_csv(
        "prediction_transitions.csv",
        ["seed", "true", "v1_prediction", "v2_prediction", "count"],
        transitions,
    )
    write_csv(
        "per_class_v1_v2.csv",
        ["seed", "version", "class", "support", "precision", "recall", "f1"],
        per_class,
    )
    write_csv(
        "matched_audit_coverage.csv",
        [
            "seed",
            "version",
            "score",
            "actual_coverage",
            "accepted_error",
            "uncalibrated_blast_average_precision",
        ],
        matched,
    )

    write_csv(
        "blast_immature_confusions.csv",
        [
            "seed",
            "version",
            "true_blasts",
            "blast_as_immature",
            "true_immature",
            "immature_as_blast",
        ],
        focal_errors,
    )
    if small:
        # Check how the v1 occlusion gap varies by original confidence and predicted class.
        occlusion = rows_from(v1_run / "development_occlusion.csv")
        dev_logits = rows_from(v1_run / "development_logits_42.csv")
        confidences = dict(
            zip((r["img_num"] for r in dev_logits), probabilities(dev_logits).max(1))
        )
        bins = {}
        for row in occlusion:
            confidence = confidences[row["img_num"]]
            band = min(int(confidence * 5), 4)
            key = (row["predicted"], band, row["outcome"])
            bins.setdefault(key, []).append(float(row["drop_nucleus"]))
        overlap = []
        for label, band in sorted({(c, b) for c, b, _ in bins}):
            correct = bins.get((label, band, "correct"), [])
            wrong = bins.get((label, band, "incorrect"), [])
            overlap.append(
                (
                    label,
                    band / 5,
                    (band + 1) / 5,
                    len(correct),
                    len(wrong),
                    np.mean(correct) if correct else np.nan,
                    np.mean(wrong) if wrong else np.nan,
                    np.mean(correct) - np.mean(wrong) if correct and wrong else np.nan,
                )
            )
        write_csv(
            "v1_nucleus_occlusion_by_confidence.csv",
            [
                "predicted_class",
                "confidence_lower",
                "confidence_upper",
                "n_correct",
                "n_wrong",
                "correct_mean_drop",
                "wrong_mean_drop",
                "gap",
            ],
            overlap,
        )
        print(
            "Comparable v1 occlusion strata with at least five cases per outcome:",
            sum(r[3] >= 5 and r[4] >= 5 for r in overlap),
        )
        return
    fig, axes = plt.subplots(
        1, len(SEEDS), figsize=(13, 4), sharex=True, sharey=True, squeeze=False
    )
    for ax, seed in zip(axes[0], SEEDS):
        for label, folder in [("1 plane", v1_run), ("10 planes", OUTPUT)]:
            rows = rows_from(folder / f"risk_coverage_{seed}_temperature_scaled.csv")
            ax.plot(
                [float(r["coverage"]) for r in rows], [float(r["risk"]) for r in rows], label=label
            )
        ax.axvline(1 - REVIEW_FRACTION, ls="--", color="gray", alpha=0.6)
        ax.set(title=f"Seed {seed}", xlabel="Coverage")
        ax.legend()
    axes[0, 0].set_ylabel("Error among accepted cells")
    fig.suptitle("Paired audit risk-coverage | temperature scaled")
    fig.tight_layout()
    fig.savefig(OUTPUT / "paired_risk_coverage.png", dpi=150)
    plt.close(fig)
    for seed in SEEDS:
        print(
            "Matched-coverage audit, seed",
            seed,
            [r[1:] for r in matched if r[0] == seed and r[2] == "temperature_scaled"],
        )
