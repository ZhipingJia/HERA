"""Calculate HERA efficiency curves, affinity scores and dynamic schedules."""

import argparse
import importlib
import json
from pathlib import Path


EXPERIMENTS = {
    "fig2": "fig2",
    "vgg16": "vgg16",
    "mask-rcnn": "mask_rcnn",
    "privatelora": "privatelora",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    selected = EXPERIMENTS if args.experiment == "all" else {
        args.experiment: EXPERIMENTS[args.experiment]
    }
    output = args.output.resolve()
    source_root = Path(__file__).resolve().parents[1]
    for protected in (source_root / "data", source_root / "hera", source_root / "tests"):
        if output == protected or protected in output.parents:
            parser.error("Output must be separate from the input data and source directories.")
    results = {}
    for name, module_name in selected.items():
        target = (output / name).resolve()
        for protected in (source_root / "data", source_root / "hera", source_root / "tests"):
            if target == protected or protected in target.parents:
                parser.error("Experiment output must not resolve inside an input or source directory.")
        module = importlib.import_module(f"hera.experiments.{module_name}")
        results[name] = module.run(target)
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (output / "run_summary.json").write_bytes(text.encode("utf-8"))
    print(text, end="")


if __name__ == "__main__":
    main()
