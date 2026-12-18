from datasets.geometry import Capture, GeoDataset, geometry_loss
from models import build_model
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from fault_experiment.datasets.faultseg import make_dataset
from fault_experiment.losses.combined import CombinedLoss
from fault_experiment.utils.checkpoint import atomic_save, load
from fault_experiment.utils.config import fingerprint
from fault_experiment.utils.seed import seed_all, seed_worker, rng_state, restore_rng
from fault_experiment.utils.logger import make_logger, write_json, append_csv
from fault_experiment.engine.optimizer import make_optimizer
from fault_experiment.engine.scheduler import make_scheduler
from fault_experiment.engine.validator import validate
from fault_experiment.engine.early_stopping import EarlyStopping


def source_hashes():
    project = Path(__file__).resolve().parents[2]
    folders = ('models', 'fault_experiment', 'datasets', 'pytorch3dunet')
    files = [project / name for name in ('runtime.py', 'train.py')]
    files += [p for folder in folders for p in (project / folder).rglob('*.py')]
    return {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def rewrite_history(output, history):
    path = output / 'metrics.csv'
    if history:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


def train(config, manifest_path, output, targets, resume=False):
    output = Path(output)
    if not resume and output.exists() and any(p.name != "warnings.jsonl" for p in output.iterdir()):
        raise FileExistsError(f'Existing run: {output}; use explicit resume')
    output.mkdir(parents=True, exist_ok=True)
    seed_all(config['training']['seed'], config['training']['deterministic'])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(config['training']['cpu_threads'])
    device = torch.device(config['training']['device'])
    if device.type == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError('Expose exactly one available CUDA GPU for this protocol')
    logger = make_logger(output)
    manifest_text = Path(manifest_path).read_text()
    manifest_hash = hashlib.sha256(manifest_text.encode()).hexdigest()
    model = build_model(config['model']).to(device)
    model._geo_capture = Capture(model, targets)
    criterion = CombinedLoss(config['loss'], config['evaluation']['spacing']).to(device)
    optimizer = make_optimizer(model, config['training'])
    scheduler = make_scheduler(optimizer, config['scheduler'])
    train_set = GeoDataset(make_dataset(config, 'train', manifest_path))
    early = EarlyStopping(**config['training']['early_stopping'])
    validation_set = make_dataset(config, 'validation', manifest_path)
    config_hash, hashes = fingerprint(config), source_hashes()
    history, best_score, start_epoch = [], -1.0, 0
    metadata = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
                    seed=config['training']['seed'],
                    parameters=sum(p.numel() for p in model.parameters()), config_sha256=config_hash,
                    manifest_sha256=manifest_hash, source_sha256=hashes)
    if resume:
        checkpoint = load(output / 'last_model.pth')
        if checkpoint['config_sha256'] != config_hash or checkpoint['manifest_sha256'] != manifest_hash:
            raise ValueError('Resume config or split differs from checkpoint')
        if checkpoint['source_sha256'] != hashes:
            raise ValueError('Source changed since checkpoint; refusing silent protocol change')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        restore_rng(checkpoint['rng'])
        start_epoch, best_score, history = checkpoint['epoch'], checkpoint['best_score'], checkpoint['history']
        early.load_state_dict(checkpoint['early_stopping'])
        rewrite_history(output, history)
    else:
        (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        (output / 'dataset_manifest.json').write_text(manifest_text)
        write_json(output / 'environment.json', metadata)
    logger.info('Start %s; %d train / %d validation; %s; %d parameters', config['experiment']['name'], len(train_set), len(validation_set), device, metadata['parameters'])
    total_epochs = config['training']['epochs']
    until = total_epochs
    if early.stopped:
        until = start_epoch
    for epoch in range(start_epoch, until):
        started = time.monotonic()
        train_set.epoch = epoch
        generator = torch.Generator().manual_seed(config['training']['seed'] + epoch)
        loader = DataLoader(train_set, batch_size=config['training']['batch_size'], shuffle=True,
                            num_workers=config['training']['num_workers'], worker_init_fn=seed_worker,
                            generator=generator, pin_memory=device.type == 'cuda', persistent_workers=False)
        model.train()
        current_lr = optimizer.param_groups[0]['lr']
        sums = dict(total=0.0, geo=0.0, segmentation=0.0, **{k: 0.0 for k in criterion.parts})
        samples = 0
        for step, (x, target, case_ids) in enumerate(loader):
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            seg_loss, components = criterion(logits, target)
            geo_loss, selected_counts = geometry_loss(model, case_ids)
            loss = seg_loss + config['s1']['lambda_geo'] * geo_loss
            components = dict(components, geo=geo_loss, segmentation=seg_loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch + 1}, step {step}')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            n = len(x)
            samples += n
            sums['total'] += float(loss.detach()) * n
            for k, value in components.items():
                sums[k] += float(value.detach()) * n
            if (step + 1) % config['training']['log_every_steps'] == 0:
                logger.info('epoch=%d step=%d/%d loss=%.6f lr=%.8g', epoch + 1, step + 1, len(loader), float(loss.detach()), current_lr)
        scores, val_loss, val_parts, cases = validate(model, validation_set, criterion, config, device)
        scheduler.step()
        row = dict(epoch=epoch + 1, lr=current_lr, next_lr=optimizer.param_groups[0]['lr'],
                   train_loss=sums['total'] / samples, val_loss=val_loss,
                   **{'train_' + k: v / samples for k, v in sums.items() if k != 'total'},
                   **{'val_' + k: v for k, v in val_parts.items()}, **scores, seconds=time.monotonic() - started)
        history.append(row)
        improved = scores[config['training']['checkpoint_metric']] > best_score
        if improved:
            best_score = scores[config['training']['checkpoint_metric']]
        early.update(scores[config['training']['checkpoint_metric']])
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                          epoch=epoch + 1, best_score=best_score, rng=rng_state(), history=history,
                          config_sha256=config_hash, manifest_sha256=manifest_hash, source_sha256=hashes,
                          early_stopping=early.state_dict())
        if improved:
            atomic_save(checkpoint, output / 'best_model.pth')
            write_json(output / 'best_validation.json', dict(epoch=epoch + 1, metrics=scores, per_volume=cases, evaluation_scope='validation_only'))
        atomic_save(checkpoint, output / 'last_model.pth')
        append_csv(output / 'metrics.csv', row)
        write_json(output / 'status.json', dict(state='training', epoch=epoch + 1, total_epochs=total_epochs, best_dice=best_score, latest=row))
        logger.info('epoch=%d/%d scores=%s seconds=%.1f', epoch + 1, total_epochs, scores, row['seconds'])
        if early.stopped:
            logger.info('Early stopping at epoch %d after %d non-improving validation epochs; restoring best weights', epoch + 1, early.bad_epochs)
            break
    best = load(output / 'best_model.pth')
    model.load_state_dict(best['model'])
    atomic_save(best['model'], output / 'best_weights.pt')
    prediction_dir = output / 'validation_predictions'
    prediction_dir.mkdir(exist_ok=True)
    scores, loss, parts, cases = validate(model, validation_set, criterion, config, device, predictions_dir=prediction_dir)
    write_json(output / 'result.json', dict(method=config['experiment']['name'], best_epoch=best['epoch'],
                                          epochs_completed=history[-1]['epoch'], early_stopped=early.stopped,
                                          metrics=scores, loss=loss, components=parts, per_volume=cases,
                                          evaluation_scope=config.get('workflow', {}).get('phase', 'validation_only_no_independent_test'), threshold=config['evaluation']['threshold']))
    write_json(output / 'status.json', dict(state='complete', epoch=history[-1]['epoch'], best_epoch=best['epoch'], early_stopped=early.stopped, metrics=scores))
    return history
