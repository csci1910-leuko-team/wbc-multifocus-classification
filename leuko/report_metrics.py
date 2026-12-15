"""Reconstruct and verify the report's main test table from saved run evidence.

Drafted with OpenAI Codex for the final submission audit. This module reads
committed records and notebook outputs without fitting models or reading images.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {42, 43, 44}
SKIP = "—"
METRICS = ("accuracy", "macro_f1", "coverage", "accepted_error")


def read_rows(name):
    with (ROOT / "experiments" / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def seeded_scores(rows, field):
    if len(rows) != len(SEEDS) or {int(row["seed"]) for row in rows} != SEEDS:
        raise ValueError(f"Expected one saved row per seed for {field}")
    values = [float(row[field]) for row in rows]
    return mean(values), stdev(values)


def saved_stream(notebook, cell):
    path = ROOT / "notebooks" / notebook
    notebook_data = json.loads(path.read_text(encoding="utf-8-sig"))
    return "".join(
        "".join(output["text"])
        for output in notebook_data["cells"][cell]["outputs"]
        if output["output_type"] == "stream"
    )


def larger_cnn(notebook):
    stream = saved_stream(notebook, 10)
    output = {}
    for metric in METRICS:
        match = re.search(
            rf"^temperature_scaled \| {metric}: ([0-9.]+) ± ([0-9.]+)$",
            stream,
            re.MULTILINE,
        )
        if not match:
            raise ValueError(f"{notebook} is missing its saved calibrated {metric} summary")
        output[metric] = tuple(map(float, match.groups()))
    return output


def r2plus1d():
    stream = saved_stream("3-sr-mz-r2plus1d18-multi-focus.ipynb", 10)
    row = next(line.split()[1:] for line in stream.splitlines() if line.startswith("temperature_scaled "))
    columns = dict(zip(METRICS, (0, 3, 6, 12), strict=True))
    if any(int(row[index + 2]) != len(SEEDS) for index in columns.values()):
        raise ValueError("The 3D CNN summary is missing seeds")
    return {metric: tuple(map(float, row[i:i+2])) for metric, i in columns.items()}


def pretrained(folder):
    scores = read_rows(f"{folder}/test_by_seed.csv")
    selective = [
        row for row in read_rows(f"{folder}/selective_by_seed.csv")
        if row["method"] == "Calibrated" and float(row["target_coverage"]) == 0.8
    ]
    return {
        "accuracy": seeded_scores(scores, "accuracy"),
        "macro_f1": seeded_scores(scores, "macro_f1"),
        "coverage": seeded_scores(selective, "realized_coverage"),
        "accepted_error": seeded_scores(selective, "selective_risk"),
    }


def main_rows():
    boosting = read_rows("gradient_boosting_test_results/test_metrics.csv")
    return {
        "Gradient boosting": {key: seeded_scores(boosting, key) for key in METRICS[:2]},
        "Larger CNN v1": larger_cnn("2-mz-larger-cnn-single-focus.ipynb"),
        "Larger CNN v2": larger_cnn("2.1-mz-larger-cnn-multi-focus.ipynb"),
        "R(2+1)D-18": r2plus1d(),
        "DINOv2 ten focus": pretrained("dinov2_multiseed_results"),
        "ResNet-34 ten focus": pretrained("resnet34_multiseed_results"),
    }


def format_row(model, metrics):
    cells = [model, "Test, 3,657"]
    for metric in METRICS:
        if metric not in metrics:
            cells.append(SKIP)
            continue
        central, spread = metrics[metric]
        cells.append(f"{100 * central:.2f} ± {100 * spread:.2f}")
    return "| " + " | ".join(cells) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the checked-in report table")
    args = parser.parse_args()
    rows = main_rows()
    rendered = [format_row(model, metrics) for model, metrics in rows.items()]
    print("| Model | Evaluation population | Accuracy | Macro-F1 | Realized coverage | Selective risk |")
    print("|---|---|---:|---:|---:|---:|")
    print("\n".join(rendered))
    if args.check:
        report = (ROOT / "reports" / "final_report.md").read_text(encoding="utf-8-sig")
        start = report.index("**Table 3.")
        end = report.index("\n\nOn the common test partition", start)
        actual = [
            line for line in report[start:end].splitlines()
            if any(line.startswith(f"| {model} |") for model in rows)
        ]
        if actual != rendered:
            raise SystemExit(
                "Report table differs from saved run evidence.\n"
                + "\n".join(f"Report: {a}\nSaved:  {b}"
                            for a, b in zip(actual, rendered, strict=False) if a != b)
            )
        print("\nAll six report rows match the saved run evidence.")


if __name__ == "__main__":
    main()
