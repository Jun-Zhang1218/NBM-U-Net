"""S1 uses exactly the R2 train-only reliable anchors and xyz PCA normals."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from models.normal_head import module


class GeoDataset(Dataset):
    def __init__(self, base):
        self.base=base
        assert tuple(base.config['data']['patch_size']) == tuple(base.config['data']['disk_shape']) == (128,128,128)
    def __len__(self): return len(self.base)
    @property
    def epoch(self): return self.base.epoch
    @epoch.setter
    def epoch(self, value): self.base.epoch=value
    def __getitem__(self, index):
        x,y=self.base[index]
        return x,y,self.base.records[index]['id']


class Capture:
    def __init__(self, model, targets):
        self.model = model
        self.targets = Path(targets)
        self.cache = {}
    def target(self, case):
        if case not in self.cache:
            with np.load(self.targets / f'{case}.npz', allow_pickle=False) as z:
                self.cache[case]={k:z[k].copy() for k in ('feature_zyx','gt_normals')}
        return self.cache[case]
    def close(self): module(self.model).latest_normal=None;self.cache.clear()


def unsigned_loss(pred, target):
    return (1-(F.normalize(pred,dim=-1)*F.normalize(target,dim=-1)).sum(-1).square()).clamp_min(0)


def geometry_loss(model, case_ids):
    assert model.training
    normal=module(model).latest_normal
    assert normal.shape[1:4] == (32,32,32)
    losses=[];count=0
    for b,case in enumerate(case_ids):
        target=model._geo_capture.target(str(case))
        coords=torch.as_tensor(target['feature_zyx'],dtype=torch.long,device=normal.device)
        gt=torch.as_tensor(target['gt_normals'],dtype=normal.dtype,device=normal.device)
        z,y,x=coords.unbind(-1)
        assert len(gt)>0
        losses.append(unsigned_loss(normal[b,z,y,x],gt).mean());count+=len(gt)
    return torch.stack(losses).mean(),dict(reliable_points=count)

