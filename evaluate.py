"""Evaluate saved outputs with the paper's FaultSeg and Thebe protocols."""
import argparse
import json
from pathlib import Path

from runtime import ROOT, add_config_argument, load_config, print_config_check, read_json, split_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--dataset", choices=("FaultSeg", "Thebe"), default="Thebe")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--probabilities", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config, args.data if args.dataset == "FaultSeg" else None)
    protocol = read_json(ROOT / "configs/thebe.json") if args.dataset == "Thebe" else config["evaluation"]
    if args.check_config:
        print_config_check(config, dataset=args.dataset, protocol=protocol)
        return
    if not all((args.data, args.probabilities, args.output)):
        parser.error("--data, --probabilities and --output are required")
    if args.output.exists():
        parser.error("--output already exists")
    if args.dataset == "FaultSeg":
        from evaluation.test20 import score
        config["workflow"]["train_only_access"] = False
        result = score(args.probabilities, split_manifest("test20", args.data)["splits"]["test"], config)
    else:
        from evaluation.thebe import score
        result = score(args.probabilities, args.data, protocol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
