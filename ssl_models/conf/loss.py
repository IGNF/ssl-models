"""Loss conf."""

from dataclasses import dataclass


@dataclass
class MAELossConfig:
    """MAE reconstruction loss, see `ssl_models.train.lit_mae.LitMAE`.

    `name` is one of "l1", "l2", "l1_norm", "l2_norm", "l1_ls", "l2_ls".
    """

    name: str = "l1_norm"


@dataclass
class DINOv3LossConfig:
    """DINO + iBOT + Gram + KoLeo / SIGReg losses and heads.

    The Gram loss, anchoring the patch similarities of the student to those of
    the EMA teacher, is always logged, and off by default (`w_gram` = 0). So is
    SIGReg (`w_sigreg` = 0), an alternative to KoLeo to spread the image-level
    embeddings (to use instead of it, with `w_koleo` = 0).

    See `ssl_models.train.lit_dino.LitDINOv3`.
    """

    # heads
    dino_prototypes: int = 2048
    ibot_prototypes: int = 4096
    head_hidden_dim: int = 2048
    head_bottleneck_dim: int = 256
    head_layers: int = 3
    # losses
    student_temp: float = 0.1
    teacher_temp_start: float = 0.04
    teacher_temp_end: float = 0.04
    teacher_temp_warmup_pct: float = 0.3
    w_dino: float = 1.0
    w_ibot: float = 1.0
    w_gram: float = 0.0
    w_koleo: float = 0.1
    w_sigreg: float = 0.0
