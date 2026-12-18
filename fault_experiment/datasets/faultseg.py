import json
import hashlib
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset
from ..transforms.compose import TrainTransform


def read_volume(path, config, expected_hash=None):
    data = config['data']
    if config.get('workflow', {}).get('train_only_access', False):
        allowed = (Path(data['root']) / 'train').resolve()
        if not Path(path).resolve().is_relative_to(allowed):
            raise PermissionError(f'Development/refit cannot read outside official training: {path}')
    x = np.fromfile(path, dtype=data['dtype']).reshape(data['disk_shape'])
    if expected_hash is not None and hashlib.sha256(x.tobytes()).hexdigest() != expected_hash:
        raise ValueError(f'Dataset bytes changed since manifest was frozen: {path}')
    return np.ascontiguousarray(x.transpose(data['transpose']), dtype=np.float32)


class FaultSeg(Dataset):
    def __init__(self, config, split, manifest):
        self.config, self.split = config, split
        self.records = json.loads(Path(manifest).read_text())['splits'][split]
        if config.get('workflow', {}).get('train_only_access', False):
            allowed = (Path(config['data']['root']) / 'train').resolve()
            for record in self.records:
                for key in ('seismic', 'label'):
                    if not Path(record[key]).resolve().is_relative_to(allowed):
                        raise PermissionError('Manifest includes data outside official training')
        self.epoch = 0
        self.transform = TrainTransform(config) if split == 'train' else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        x = read_volume(row['seismic'], self.config, row.get('seismic_sha256'))
        y = read_volume(row['label'], self.config, row.get('label_sha256'))
        if self.transform:
            # Independent of model RNG, loader workers, and number of loss operations.
            rng = np.random.default_rng(np.random.SeedSequence([self.config['training']['seed'], self.epoch, index]))
            return self.transform(x, y, rng)
        return row['id'], x, y


def make_dataset(config, split, manifest):
    registry = {'faultseg': FaultSeg}
    return registry[config['data']['name']](config, split, manifest)
