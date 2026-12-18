"""The frozen depth-slab accumulation order and Thebe input layout."""
import itertools
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from fault_experiment.engine.inference import origins
from fault_experiment.transforms.normalization import ZScoreNormalize


def open_chunks(root, kind, protocol):
    root = Path(root)
    chunks = [
        np.load(root / "data" / kind / "test" / f"{kind}test{i}.npy", mmap_mode="r", allow_pickle=False)
        for i in range(1, protocol["slabs"] + 1)
    ]
    crosslines, inlines, time = protocol["raw_shape"]
    if sum(a.shape[0] for a in chunks) != crosslines or any(a.shape[1:] != (inlines, time) for a in chunks):
        raise ValueError("Unexpected shape for the complete seven-block Thebe Test7 set")
    return chunks


def crossline(chunks, index, lo, hi):
    for chunk in chunks:
        if index < len(chunk):
            return chunk[index, :, lo:hi].T
        index -= len(chunk)
    raise IndexError(index)


def infer_roi(model, config, root, output, protocol):
    x = open_chunks(root, "seis", protocol)
    crosslines, inlines, samples = protocol["raw_shape"]
    start, end = protocol["roi"]
    patch, stride = protocol["patch"], protocol["stride"]
    zs = [z for z in origins(samples, patch, stride) if z < end and z + patch > start]
    ys, xs = origins(inlines, patch, stride), origins(crosslines, patch, stride)
    coverage = np.zeros((inlines, crosslines), np.uint8)
    for y, a in itertools.product(ys, xs):
        coverage[y:y+patch, a:a+patch] += 1
    normalize = ZScoreNormalize(config["normalization"]["eps"])
    device = config["training"]["device"]
    model.eval()
    with tempfile.TemporaryDirectory(prefix="slabs-", dir=output) as temp:
        temp = Path(temp)
        for z in zs:
            raw = np.ascontiguousarray(np.concatenate(
                [a[:, :, z:z+patch].astype(np.float32) for a in x], axis=0).transpose(2, 1, 0))
            sums = np.zeros(raw.shape, np.float32)
            with torch.inference_mode():
                for y, a in itertools.product(ys, xs):
                    region = (slice(None), slice(y, y+patch), slice(a, a+patch))
                    window = torch.from_numpy(normalize(raw[region])[None, None]).to(device)
                    probability = model(window).float()[0, 0].cpu().sigmoid().numpy()
                    sums[region] += probability
            np.save(temp / f"z{z:04d}.npy", sums)
            del raw, sums
            print(f"Depth slab {z} complete", flush=True)
        merged = np.lib.format.open_memmap(temp / "roi_sums.npy", mode="w+", dtype=np.float32,
                                           shape=(end-start, inlines, crosslines))
        merged[:] = 0
        count_z = np.zeros(end-start, np.uint8)
        for z in zs:
            lo, hi = max(z, start), min(z + patch, end)
            merged[lo-start:hi-start] += np.load(temp / f"z{z:04d}.npy", mmap_mode="r")[lo-z:hi-z]
            count_z[lo-start:hi-start] += 1
        merged.flush()
        assert count_z.min() > 0
        partial = output / "probability_ROI.partial.npy"
        result = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                           shape=(crosslines, end-start, inlines))
        for i in range(crosslines):
            result[i] = merged[:, :, i] / (count_z[:, None].astype(np.float32) *
                                            coverage[:, i][None, :].astype(np.float32))
        result.flush()
        del result, merged
        os.replace(partial, output / "probability_ROI.npy")
