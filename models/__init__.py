"""The NBM-U-Net model with the paper's parameter names and initialization."""

from fault_experiment.models.unet3d import FaultUNet3D
from .skip_attention import install


def build_model(settings):
    return install(FaultUNet3D(settings))
