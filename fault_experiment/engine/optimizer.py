import torch


def make_optimizer(model, config):
    if config['optimizer'] != 'Adam':
        raise ValueError('Unknown optimizer')
    return torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
