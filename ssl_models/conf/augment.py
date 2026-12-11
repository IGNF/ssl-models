"""Augmentation conf used by the Lightning modules only.

Augmentations are applied on GPU by `ssl_models.train.augment.Augment`, one per
view type, instantiated with `Augment(dataset, **vars(transform), **vars(view))`
from the transform shared by the views of an augmentation config and the view
config: parameters left out of a config take the defaults of `Augment`.
Pretraining uses the `augment` config of the SSL models (global views, and local
views for DINO), probing and finetuning the `augment_downstream` config of all
models (a single view per phase).
Read-time augmentations (random crop and dates) are set in the data config.
"""

from dataclasses import dataclass, field


@dataclass
class TransformConfig:
    """Transform shared by the views of an augmentation (by default: flips only).

    Geometric transforms are shared by all modalities and dates of a view,
    photometric ones (after rescaling) apply to the inputs only.
    """

    # geometric
    interpolate: str = "bilinear"
    flip: bool = True
    ratio: list[float] = field(default_factory=lambda: [1.0, 1.0])
    # photometric
    jitter_prob: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    blur_sigma: list[float] = field(default_factory=lambda: [0.1, 2.0])
    blur_min_size: int = 32


@dataclass
class ViewConfig:
    """Views of one type (by default: a single view of the full extent).

    `num_views` random crops of side fraction in `scale` (squared to get the area
    fraction), resampled to `size_ratio` times the image sizes. `blur_probs` gives
    the blur probability of each view, the last value being used for the remaining
    views.
    """

    num_views: int = 1
    size_ratio: float = 1.0
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0])
    blur_probs: list[float] = field(default_factory=lambda: [0.0])


@dataclass
class AugmentConfig:
    """Pretraining augmentation: global views, and local views if `num_views` > 0."""

    transform: TransformConfig = field(default_factory=TransformConfig)
    global_view: ViewConfig = field(default_factory=ViewConfig)
    local_view: ViewConfig = field(default_factory=lambda: ViewConfig(num_views=0))


@dataclass
class DINOv3AugmentConfig(AugmentConfig):
    """DINOv3 multi-crop pretraining augmentation."""

    transform: TransformConfig = field(
        default_factory=lambda: TransformConfig(
            ratio=[3 / 4, 4 / 3],
            jitter_prob=0.8,
            brightness=0.2,
            contrast=0.2,
        ),
    )
    global_view: ViewConfig = field(
        default_factory=lambda: ViewConfig(
            num_views=2,
            scale=[0.566, 1.0],
            blur_probs=[1.0, 0.1],
        ),
    )
    local_view: ViewConfig = field(
        default_factory=lambda: ViewConfig(
            num_views=8,
            size_ratio=0.4375,
            scale=[0.224, 0.566],
            blur_probs=[0.5],
        ),
    )


@dataclass
class DownstreamAugmentConfig:
    """Probing and finetuning augmentation: a single view per phase (by default, of
    the full extent at the image sizes)."""

    transform: TransformConfig = field(default_factory=TransformConfig)
    probe_view: ViewConfig = field(default_factory=ViewConfig)
    finetune_view: ViewConfig = field(default_factory=ViewConfig)
