from torch.optim.lr_scheduler import CosineAnnealingLR


def make_scheduler(optimizer, config):
    if config['name'] != 'cosine' or config['step_unit'] != 'epoch':
        raise ValueError('Unsupported scheduler')
    return CosineAnnealingLR(optimizer, T_max=config['T_max'], eta_min=config['eta_min'])
