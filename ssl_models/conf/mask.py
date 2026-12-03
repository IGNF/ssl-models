"""Mask conf."""

from dataclasses import dataclass


@dataclass
class MAEMaskConfig:
    """MAE masking, see `ssl_models.ssl.mae.MAE`."""

    mask_ratio: float = 0.75
    mask_scale: float = 0.0
    mask_mod: float | None = 0.25
    mask_bands: float | None = None
    mask_dates: float | None = 0.25
    mask_loc: float | None = 0.25

