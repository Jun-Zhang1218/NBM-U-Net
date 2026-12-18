"""Train on Fold-0 Train160 with validation and checkpoint selection on Val40."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from runtime import add_config_argument, load_config, print_config_check, split_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--faultseg-root", type=Path)
    parser.add_argument("--geometry-targets", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--resume", action="store_true", help="Resume only a trusted run created by this script")
    args = parser.parse_args()
    config = load_config(args.config, args.faultseg_root, args.device)
    manifest = split_manifest("fold0", config["data"]["root"])
    if args.check_config:
        print_config_check(config, splits={k: len(v) for k, v in manifest["splits"].items()})
        return
    if args.output is None or args.geometry_targets is None:
        parser.error("--output and --geometry-targets are required")
    if any(not (args.geometry_targets / (r["id"] + ".npz")).is_file()
           for r in manifest["splits"]["train"]):
        parser.error("Prepare the Train160 geometry targets with prepare_geometry.py first")
    from tempfile import TemporaryDirectory
    from fault_experiment.engine.training import train
    from fault_experiment.utils.warning_policy import WarningPolicy

    if args.output.exists() and not args.resume and any(args.output.iterdir()):
        parser.error("--output already contains a run")
    if args.resume and not (args.output / "last_model.pth").is_file():
        parser.error("--resume requires a last_model.pth from this run")
    with TemporaryDirectory(prefix="nbm-split-") as temporary:
        path = Path(temporary) / "fold0.json"
        path.write_text(json.dumps(manifest, indent=2))
        with WarningPolicy(args.output / "warnings.jsonl"):
            train(config, path, args.output, args.geometry_targets, resume=args.resume)


if __name__ == "__main__":
    main()
