from torch import nn
from pytorch3dunet.unet3d.model import UNet3D
from .deterministic_ops import DeterministicMaxPool3d, DeterministicNearest3d


class FaultUNet3D(UNet3D):
    def __init__(self, config):
        if config['dropout_type'] != 'Dropout3d' or config['dropout_location'] != 'bottleneck':
            raise ValueError('Protocol requires bottleneck Dropout3d')
        super().__init__(in_channels=config['in_channels'], out_channels=config['out_channels'],
                         f_maps=config['f_maps'], layer_order=config['layer_order'],
                         num_groups=config['num_groups'], is_segmentation=False, dropout_prob=0.0)
        if any(isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) for m in self.modules()):
            raise ValueError('Unexpected dropout in upstream feature blocks')
        for encoder in self.encoders:
            if encoder.pooling is not None:
                encoder.pooling = DeterministicMaxPool3d()
        for decoder in self.decoders:
            decoder.upsampling = DeterministicNearest3d()
        self.encoders[-1] = nn.Sequential(self.encoders[-1], nn.Dropout3d(config['dropout_p']))
