"""Loss conf."""

from dataclasses import dataclass


@dataclass
class MAELossConfig:
    """MAE reconstruction loss, see `ssl_models.train.lit_mae.LitMAE`.

    `name` is one of "l1", "l2", "l1_norm", "l2_norm", "l1_ls", "l2_ls".
    """

    name: str = "l1_norm"

