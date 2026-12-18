# NBM-U-Net

NBM-U-Net segments faults from a single seismic amplitude volume. A locally supervised normal head guides bilateral vertical-shift matching at the coarse decoder stage. The three evidence channels represent zero-shift correspondence, the best nonzero-shift correspondence, and their signed difference. Masked evidence enhances the coarse decoder features and conditions a bounded gate at the next skip connection.

## Environment

The paper runs used Python 3.11.16, PyTorch 2.11.0 with CUDA 13.0, FP32 and deterministic execution on one NVIDIA A40 per run. Use a clean Python 3.11 environment and a Linux x86-64 C++ compiler for the optional Thebe evaluator.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
~~~

For Thebe scoring, install the tested OpenCV wheel separately. Its package metadata caps NumPy below the version used by the frozen scorer, which loaded OpenCV from an isolated vendor directory. The paper combination was OpenCV 4.12.0.88 with NumPy 2.4.6.

~~~sh
python -m pip install --no-deps opencv-python-headless==4.12.0.88
python -m pip install Cython==3.3.0 setuptools wheel
python evaluation/build_bsds.py
~~~

The build command downloads a small pinned BSDS source archive, verifies its checksum, applies the frozen single-annotation and no-thinning settings, and builds a local extension. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Data

| Data | Download |
|---|---|
| FaultSeg3D 2019 synthetic dataset | [Wu et al. data folder](https://drive.google.com/drive/folders/1FcykAxpqiy2NpLP1icdatrrSQgLRXLP8) |
| Thebe | [Harvard Dataverse](https://doi.org/10.7910/DVN/YBYGBK) |
| F3 and Kerry-3D | [Fault-Net test data folder](https://drive.google.com/drive/folders/1LEHd2VO9TZTOjrMuAQ7I446OfYDgcdWo) |

- **FaultSeg.** Keep the original `train/seis`, `train/fault`, `validation/seis` and `validation/fault` directories under `data/FaultSeg`. The original training pool contains 200 pairs of 128³ volumes. `splits/fold0.json` selects Train160 and Val40 from those pairs. The 20 pairs in the publisher’s `validation` folder are the independent Test20 set. `splits/test20.json` lists them separately. The loader checks the original file hashes and transforms the axes before normalization.
- **Thebe.** Under `data/Thebe`, place `data/seis/test/seistest1.npy` through `seistest7.npy` and `data/fault/test/faulttest1.npy` through `faulttest7.npy`. Test7 comprises all seven blocks and 703 crosslines. The inference ROI uses samples 800–1299 and all 3174 inlines. Scoring samples crosslines 0–700 every five, resizes to 166×1058 with linear interpolation, and uses 99 thresholds from 0.01 to 0.99. See `configs/thebe.json`.
- **Field surveys.** The Fault-Net folder contains `F3.npy` and `Kerry_full.npy`. Use these files with their original axis order. Opunake inference can use a separately obtained `opunake3D.hdf5` containing `/seismic`. No HDF5 download URL is provided.

Inference applies per-window z-score normalization with a float64 mean and population standard deviation, 128³ windows, stride 64, edge alignment, and equal-weight averaging of probabilities. Train160 uses the frozen photometric augmentation and training-only PCA normals. Geometry preparation below regenerates those targets locally.

## Run the paper configuration

The seed configurations are `configs/seed42.yaml`, `configs/seed43.yaml` and `configs/seed44.yaml`. The commands below use seed 43. The output directories are created locally.

### Train

~~~sh
python prepare_geometry.py --config configs/seed43.yaml --faultseg-root data/FaultSeg \
  --output runs/geometry
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/seed43.yaml \
  --faultseg-root data/FaultSeg --geometry-targets runs/geometry --output runs/seed43
~~~

The trainer selects the best checkpoint by Val40 Dice and exports the inference tensors as `best_weights.pt` in the run directory. Use the same preparation for the three seeds. Only resume a trusted training run created by this project.

### Infer and score FaultSeg Test20

~~~sh
CUDA_VISIBLE_DEVICES=0 python inference.py --config configs/seed43.yaml --dataset FaultSeg \
  --data data/FaultSeg --weights runs/seed43/best_weights.pt --output runs/test20
python evaluate.py --config configs/seed43.yaml --dataset FaultSeg \
  --data data/FaultSeg --probabilities runs/test20 --output runs/test20_scores.json
~~~

### Infer and score Thebe Test7

~~~sh
CUDA_VISIBLE_DEVICES=0 python inference.py --config configs/seed43.yaml --dataset Thebe \
  --data data/Thebe --weights runs/seed43/best_weights.pt --output runs/thebe
python evaluate.py --config configs/seed43.yaml --dataset Thebe \
  --data data/Thebe --probabilities runs/thebe/probability_ROI.npy --output runs/thebe_scores.json
~~~

The Thebe scorer reports AP, ODS and OIS using BSDS boundary matching with the native seed reset to 42 before each match. The sliding-window slab workspace needs substantial temporary disk space. Use separate output directories for separate runs.

### Infer on a field survey

~~~sh
CUDA_VISIBLE_DEVICES=0 python inference.py --config configs/seed43.yaml --dataset F3 \
  --data data/F3.npy --weights runs/seed43/best_weights.pt --output runs/f3
~~~

For the other surveys, select `Kerry-3D` or `Opunake-3D` and pass the corresponding NPY or HDF5 file. Field output probabilities follow time × crossline × inline order. The paper's fixed visualization threshold is 0.50.

