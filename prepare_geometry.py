"""Rebuild the two arrays consumed by geometry supervision from Fold-0 Train160."""
import argparse
from pathlib import Path
import os

import numpy as np

from datasets.pca_fit import fit_gt
from fault_experiment.datasets.faultseg import read_volume
from runtime import ROOT, add_config_argument, load_config, print_config_check, read_json, split_manifest


def prepare(config, output):
    targets = split_manifest("fold0", config["data"]["root"])["splits"]["train"]
    geometry = read_json(ROOT / "configs/geometry.json")
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for row in targets:
        label = read_volume(row["label"], config, row["label_sha256"])
        fitted = fit_gt(label, geometry)
        dest = output / (row["id"] + ".npz")
        temporary = dest.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, feature_zyx=fitted["feature_zyx"],
                                gt_normals=fitted["gt_normals"].astype(np.float32))
        os.replace(temporary, dest)
        count += len(fitted["gt_normals"])
    print(f"Prepared {len(targets)} training volumes with {count} reliable anchors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--faultseg-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config, args.faultseg_root)
    if args.check_config:
        print_config_check(config, geometry=read_json(ROOT / "configs/geometry.json"))
        return
    if args.output is None:
        parser.error("--output is required")
    prepare(config, args.output)


if __name__ == "__main__":
    main()
