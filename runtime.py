"""Configuration and file handling for the public entry points."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text())


def load_config(path, data_root=None, device=None):
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    if config["training"]["seed"] not in {42, 43, 44}:
        raise ValueError("Use one of the three paper configurations")
    root = data_root if data_root is not None else config["data"]["root"]
    config["data"]["root"] = str(Path(root).expanduser().resolve())
    if device:
        config["training"]["device"] = device
    return config


def split_manifest(name, data_root):
    manifest = read_json(ROOT / "splits" / (name + ".json"))
    root = Path(data_root).resolve()
    for group in manifest["splits"].values():
        for record in group:
            for key in ("seismic", "label"):
                source = (root / record[key]).resolve()
                if not source.is_relative_to(root):
                    raise ValueError("Split row resolves outside the FaultSeg root")
                record[key] = str(source)
    return manifest


def add_config_argument(parser):
    parser.add_argument("--config", type=Path, default=ROOT / "configs/seed43.yaml")
    parser.add_argument("--check-config", action="store_true", help="Load configuration without data or compute")


def print_config_check(config, **details):
    print(json.dumps({"model": "NBM-U-Net", "seed": config["training"]["seed"], **details}, indent=2))
