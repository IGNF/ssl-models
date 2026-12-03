"""Augmentation conf used by the Lightning modules only.

Augmentations are applied on GPU by `ssl_models.train.augment.Augment`, which is
instantiated with `Augment(dataset, **vars(augment))`: parameters left out of a
config take the defaults of `Augment` (no crop, no jitter, no blur, a single
global view and no local view). By default, a single view of the full extent,
with flip (also at val/test).
Read-time augmentations (random crop and dates) are set in the data config.
"""

from dataclasses import dataclass


@dataclass
class AugmentConfig:
    """Single-view GPU augmentation, see `ssl_models.train.augment.Augment`."""

    # geometric (shared by all modalities and dates of a view)
    interpolate: str = "bilinear"
    flip: bool = True

