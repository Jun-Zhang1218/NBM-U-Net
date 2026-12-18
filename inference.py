"""Paper inference for FaultSeg Test20, Thebe Test7 and real survey volumes."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from datasets.thebe import infer_roi
from fault_experiment.datasets.faultseg import read_volume
from fault_experiment.engine.inference import predict_volume
from fault_experiment.utils.seed import seed_all
from models import build_model
from runtime import ROOT, add_config_argument, load_config, print_config_check, read_json, split_manifest


def load_model(config, path):
    settings = config["training"]
    seed_all(settings["seed"], settings["deterministic"])
    torch.set_num_threads(settings["cpu_threads"])
    model = build_model(config["model"])
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("model", weights), strict=True)
    return model.requires_grad_(False).to(settings["device"]).eval()


def load_field(path, field):
    if "dataset" in field:
        import h5py
        with h5py.File(path, "r") as stream:
            raw = stream[field["dataset"]][...]
    else:
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(raw.shape) != field["shape"] or raw.dtype != np.float32:
        raise ValueError(f"Expected float32 field with shape {field['shape']}")
    return np.ascontiguousarray(raw.transpose(field["transpose"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    fields = read_json(ROOT / "configs/field.json")
    parser.add_argument("--dataset", choices=("FaultSeg", "Thebe", *fields))
    parser.add_argument("--data", type=Path, help="FaultSeg/Thebe directory or survey file")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    config = load_config(args.config, args.data if args.dataset == "FaultSeg" else None, args.device)
    if args.check_config:
        print_config_check(config, patch=config["data"]["patch_size"], stride=config["evaluation"]["stride"])
        return
    if not all((args.dataset, args.data, args.weights, args.output)):
        parser.error("--dataset, --data, --weights and --output are required")
    if args.output.exists():
        parser.error("--output must be a new directory")
    model = load_model(config, args.weights)
    args.output.mkdir(parents=True)
    device = config["training"]["device"]
    if args.dataset == "Thebe":
        infer_roi(model, config, args.data, args.output, read_json(ROOT / "configs/thebe.json"))
    elif args.dataset == "FaultSeg":
        config["workflow"]["train_only_access"] = False
        for row in split_manifest("test20", args.data)["splits"]["test"]:
            raw = read_volume(row["seismic"], config, row["seismic_sha256"])
            np.save(args.output / (row["id"] + "_probability.npy"), predict_volume(model, raw, config, device))
    else:
        raw = load_field(args.data, fields[args.dataset])
        np.save(args.output / "probability.npy", predict_volume(model, raw, config, device))


if __name__ == "__main__":
    main()
