"""Augmentation conf used by the Lightning modules only.

Augmentations are applied on GPU by `ssl_models.train.augment.Augment`, one per
view type, instantiated with `Augment(dataset, **vars(transform), **vars(view))`
from the transform shared by the views of an augmentation config and the view
config: parameters left out of a config take the defaults of `Augment`.
Pretraining uses the `augment` config of the SSL models (global views, and local
views for DINO), finetuning and post-training the `augment_downstream` config of
all models (a single view per phase).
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
    fraction), resampled to `size_ratio` times the image sizes: the resolution varies
    with the crop scale. With `fixed_resolution`, `size_ratio` gives the size of the
    largest crops, and the smaller ones are resampled to the same resolution: the view
    sizes vary with the crop scale, drawn per batch. `blur_probs` gives the blur
    probability of each view, the last value being used for the remaining views.

    For the supervised phases, each view is mixed with another one of the batch, by
    CutMix with probability `cutmix_prob` (box of up to half the area) or by Mixup
    with probability `mixup_prob` (weights drawn from Beta(`mixup_alpha`,
    `mixup_alpha`)), and left unmixed otherwise.
    """

    num_views: int = 1
    size_ratio: float = 1.0
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0])
    fixed_resolution: bool = False
    blur_probs: list[float] = field(default_factory=lambda: [0.0])
    cutmix_prob: float = 0.0
    mixup_prob: float = 0.0
    mixup_alpha: float = 0.2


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
            jitter_prob=0.8,
            brightness=0.2,
            contrast=0.2,
        ),
    )
    global_view: ViewConfig = field(
        default_factory=lambda: ViewConfig(
            num_views=2,
            size_ratio=0.5,
            scale=[0.5, 1.0],
        ),
    )
    local_view: ViewConfig = field(
        default_factory=lambda: ViewConfig(
            num_views=8,
            size_ratio=0.218,
            scale=[0.218, 0.4375],
        ),
    )


@dataclass
class DownstreamAugmentConfig:
    """Finetuning and post-training augmentation: a single view per phase, by
    default of the full extent, at the image sizes in finetuning and at twice the
    image sizes in post-training, with brightness/contrast jitter and CutMix /
    Mixup."""

    transform: TransformConfig = field(
        default_factory=lambda: TransformConfig(
            jitter_prob=0.8,
            brightness=0.4,
            contrast=0.4,
        ),
    )
    finetune_view: ViewConfig = field(
        default_factory=lambda: ViewConfig(cutmix_prob=0.4, mixup_prob=0.4),
    )
    posttrain_view: ViewConfig = field(
        default_factory=lambda: ViewConfig(
            size_ratio=2,
            cutmix_prob=0.4,
            mixup_prob=0.4,
        ),
    )
