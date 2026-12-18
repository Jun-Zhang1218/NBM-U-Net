import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def hd95(prediction, target, spacing):
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        # Finite worst-case diagonal penalty, fixed for all models and explicitly logged.
        return float(np.linalg.norm((np.array(target.shape) - 1) * spacing))
    structure = generate_binary_structure(3, 1)
    pred_surface = prediction ^ binary_erosion(prediction, structure=structure, border_value=0)
    true_surface = target ^ binary_erosion(target, structure=structure, border_value=0)
    to_true = distance_transform_edt(~true_surface, sampling=spacing)[pred_surface]
    to_pred = distance_transform_edt(~pred_surface, sampling=spacing)[true_surface]
    return float(np.percentile(np.concatenate((to_true, to_pred)), 95))
