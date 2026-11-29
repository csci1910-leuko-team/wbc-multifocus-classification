"""Run an archived experiment from a checkout with local or mounted Drive paths."""

import argparse
import csv
import json
from pathlib import Path
import tempfile
import uuid

from .config import MODELS, ROOT, load_config
from .dataset import VALIDATION_SPLIT, load_validation_rows, verify_split


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/raw/multi-focus-wbc-dataset.zip"
    )
    parser.add_argument("--split", type=Path, default=ROOT / "data/data_split.csv")
    parser.add_argument(
        "--validation-split",
        type=Path,
        default=VALIDATION_SPLIT,
        help="Frozen CNN development/audit CSV",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--reference-run", type=Path, help="Completed matching v1 run directory for v2"
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify configuration and fixed split only"
    )
    args = parser.parse_args(argv)
    config = load_config(args.model)
    verify_split(args.split)
    if args.check:
        if args.model != "gradient_boosting":
            with args.split.open(encoding="utf-8-sig", newline="") as stream:
                load_validation_rows(csv.DictReader(stream), args.validation_split)
        print(json.dumps(config, indent=2))
        return
    if not args.dataset.is_file():
        parser.error(f"Park dataset ZIP missing: {args.dataset}")
    if args.model.endswith("v2") and not args.reference_run:
        parser.error("Supply the corresponding v1 directory with --reference-run")
    output = args.output_root / args.model / uuid.uuid4().hex
    output.mkdir(parents=True)
    print(f"Run directory: {output}", flush=True)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    if args.model == "gradient_boosting":
        from .gradient_boosting import run

        run(config, args.dataset, args.split, output)
    else:
        from .modeling.train import run

        with tempfile.TemporaryDirectory() as cache:
            run(
                config,
                args.dataset,
                args.split,
                output,
                Path(cache),
                args.reference_run,
                args.validation_split,
            )
    (output / "COMPLETE").touch()


if __name__ == "__main__":
    main()
