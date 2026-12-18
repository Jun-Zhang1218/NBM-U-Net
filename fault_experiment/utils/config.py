import copy
import hashlib
import json
from pathlib import Path
import yaml


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path):
    path = Path(path).resolve()
    obj = yaml.safe_load(path.read_text())
    parent = obj.pop('extends', None)
    config = merge(load_config(path.parent / parent), obj) if parent else obj
    if config['scheduler']['T_max'] != config['training']['epochs']:
        raise ValueError('T_max must equal total epochs')
    if config['scheduler']['step_unit'] != 'epoch':
        raise ValueError('Only epoch scheduling is permitted')
    if config['loss']['branch_weight'] != 0:
        raise ValueError('Branch loss has no agreed mathematical definition; keep disabled')
    early = config['training']['early_stopping']
    if early.get('patience', 15) < 1 or early.get('min_delta', 0.0) < 0:
        raise ValueError('Invalid early stopping parameters')
    if config.get('workflow', {}).get('phase') == 'final_refit' and early['enabled']:
        raise ValueError('Full-data refit has no validation set; early stopping must be disabled')
    if config['training']['precision'] != 'float32':
        raise ValueError('Only the fixed float32 protocol is implemented')
    if config['normalization']['name'] != 'zscore':
        raise ValueError('Unsupported normalization')
    evaluation = config['evaluation']
    if evaluation['random_augmentation'] or evaluation['postprocessing'] != 'none':
        raise ValueError('Evaluation must be deterministic with no postprocessing')
    if evaluation['empty_hd95'] != 'volume_diagonal' or evaluation['empty_target_pr_auc'] != 0:
        raise ValueError('Unsupported empty mask convention')
    if evaluation['hd95_method'] != 'pooled_bidirectional_surface_distances_6connectivity':
        raise ValueError('Unsupported HD95 definition')
    if evaluation['threshold_policy'] != 'fixed_0.5_no_search' or evaluation['threshold'] != 0.5:
        raise ValueError('Current fixed-threshold protocol uses 0.5')
    if config['training']['checkpoint_metric'] != 'dice':
        raise ValueError('Current checkpoint selection uses macro Dice')
    return config


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def protocol(config):
    result = copy.deepcopy(config)
    result.pop('experiment', None)
    result.pop('loss', None)
    return result
