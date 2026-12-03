"""Model conf."""

from dataclasses import dataclass, field

from hydra_zen import store

from ssl_models.conf.augment import AugmentConfig
from ssl_models.conf.loss import MAELossConfig
from ssl_models.conf.mask import MAEMaskConfig


@dataclass
class ModelConfig:
    """Shared model config.

    The EMA model (if any) is updated at each step in pretraining, with a
    momentum following a cosine from `ema_momentum` (default
    `1 - 1 / (0.2 * nb of steps)`) to `ema_momentum_end` (constant if None), and
    at each epoch in probing / finetuning, with a constant momentum
    `1 - 1 / (0.2 * nb of epochs)`.
    """

    fusion_mode: str = "group"
    type_head: str = "attentive"
    use_date_enc: bool = True
    ema_momentum: float | None = None
    ema_momentum_end: float | None = None


@store(group="model", name="baseline_model")
@dataclass
class BaselineConfig(ModelConfig):  # noqa: D101
    model: str = "dinov2"
    model_size: str = "small"
    freeze: bool = False
    weight_source: str = "imagenat"
    pretrained_path: str = None
    keep_norm: bool = True
    use_ema: bool = True
    version: str = None

    augment: AugmentConfig = field(default_factory=AugmentConfig)


@store(group="model", name="mae_model")
@dataclass
class MAEConfig(ModelConfig):  # noqa: D101
    inter_depth: int = 3  # nb of blocks with all mods
    model_size: str = "tiny"
    use_ema: bool = True
    condition: bool = False
    max_condition: int | None = None
    # MAE backbone (see `ssl_models.ssl.mae.MAE`), defaults match the former
    # `vit_pytorch` implementation (except for the decoder MLP width)
    norm: str = "layernorm"
    ffn: str = "mlp"
    layerscale_init: float | None = None
    drop_path: float = 0.0
    qkv_bias: bool = False
    inter_norm: bool = True  # norm before the inter encoder
    trunc_normal_init: bool = False
    patch_norm: bool = True
    pos_enc: str = "abs"  # "abs" (sin-cos) or "rope"
    use_cls: bool = False
    num_registers: int = 0
    rope_base: float = 100.0
    rope_shift: float | None = None
    rope_jitter: float | None = None
    rope_rescale: float | None = None

    augment: AugmentConfig = field(default_factory=AugmentConfig)
    mask: MAEMaskConfig = field(default_factory=MAEMaskConfig)
    loss: MAELossConfig = field(default_factory=MAELossConfig)

