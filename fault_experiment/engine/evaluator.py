import numpy as np
import torch
from .inference import predict_volume
from ..metrics.manager import MetricManager


def evaluate(model, dataset, criterion, config, device, predictions_dir=None):
    model.eval()
    manager, rows, loss_sum = MetricManager(config['evaluation']), [], 0.0
    component_sum = {k: 0.0 for k in criterion.parts}
    for index in range(len(dataset)):
        case_id, raw, target = dataset[index]
        probability, raw_logits = predict_volume(model, raw, config, device, return_logits=True)
        row = dict(case_id=case_id, **manager.case(probability, target))
        rows.append(row)
        # Original logits for one window; reconstructed probabilities' logits otherwise.
        with torch.no_grad():
            y = torch.from_numpy(target[None, None]).to(device)
            logits = torch.from_numpy(raw_logits[None, None]).to(device)
            loss, components = criterion(logits, y)
        loss_sum += float(loss)
        for key, value in components.items():
            component_sum[key] += float(value)
        if predictions_dir is not None:
            np.save(predictions_dir / (case_id.replace('/', '_') + '.npy'), probability)
    return manager.aggregate(rows), loss_sum / len(rows), {k: v / len(rows) for k, v in component_sum.items()}, rows
