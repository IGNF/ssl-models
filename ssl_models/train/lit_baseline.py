"""Baseline Lightning Module."""

from typing import Literal

import torch

from ssl_models.baselines.croma import CROMABaseline
from ssl_models.baselines.dinov2 import Dinov2Baseline
from ssl_models.baselines.dofa import DOFABaseline
from ssl_models.baselines.prithvi import PrithviBaseline
from ssl_models.baselines.satmae import SatMAEBaseline
from ssl_models.baselines.terramind import TerramindBaseline
from ssl_models.conf.augment import AugmentConfig, DownstreamAugmentConfig
from ssl_models.conf.dataset.utils import DatasetConfig
from ssl_models.train.lit_base import LitBase

torch.set_float32_matmul_precision(precision="medium")


class LitBaseline(LitBase):
    """Baseline module for fine-tuning and post-training (no pretraining).

    The baselines have fixed grid sizes: their views must be at the image sizes.
    """

    def __init__(  # noqa: PLR0913
        self,
        # shared args
        dataset: DatasetConfig,
        augment: AugmentConfig,
        augment_downstream: DownstreamAugmentConfig,
        model: Literal["dinov2", "dofa", "croma", "prithvi", "satmae", "terramind"],
        fusion_mode: Literal["shared", "monotemp", "mod", "late-croma", "inter-croma"],
        model_size: Literal["small", "base", "large"],
        type_head: Literal["linear", "attentive"] = "attentive",
        weight_source: str = "imagenat",
        pretrained_path: str | None = None,
        freeze: bool = False,
        use_ema: bool = False,
        ema_momentum: float | None = None,
        ema_momentum_end: float | None = None,
        keep_norm: bool = True,
        use_date_enc: bool = True,
        **kwargs,  # noqa: ANN003
    ) -> None:
        super().__init__(
            dataset=dataset,
            augment=augment,
            augment_downstream=augment_downstream,
        )

        model_args = {
            "dataset": dataset,
            "fusion_mode": fusion_mode,
            "backbone_size": model_size,
            "freeze": freeze,
            "pretrained_path": pretrained_path,
            "type_head": type_head,
            "use_date_enc": use_date_enc,
            "keep_norm": keep_norm,
        }
        match model:
            case "dinov2" | "dofa":
                if fusion_mode not in ("shared", "monotemp"):
                    msg = f"Fusion mode {fusion_mode} not supported with {model}."
                    raise ValueError(msg)
            case "croma":
                if fusion_mode not in ("late-croma", "inter-croma"):
                    msg = f"Fusion mode {fusion_mode} not supported with {model}."
                    raise ValueError(msg)
            case "satmae" | "prithvi":
                if fusion_mode != "mod":
                    msg = f"Fusion mode {fusion_mode} not supported with {model}."
                    raise ValueError(msg)
            case "terramind":
                if fusion_mode != "shared":
                    msg = f"Fusion mode {fusion_mode} not supported with {model}."
                    raise ValueError(msg)
            case _:
                msg = f"Invalid model name {model}. Not implemented"
                raise ValueError(msg)

        match model:
            case "dinov2":
                model_args = {**model_args, "weight_source": weight_source}
                self.model = Dinov2Baseline(**model_args)
            case "dofa" | "croma" | "satmae":
                model_dict = {
                    "dofa": DOFABaseline,
                    "croma": CROMABaseline,
                    "satmae": SatMAEBaseline,
                }
                self.model = model_dict[model](**model_args)
            case "prithvi":
                model_args = {**model_args, "version": kwargs.get("version", "v2")}
                self.model = PrithviBaseline(**model_args)
            case "terramind":
                model_args = {**model_args, "version": kwargs.get("version", "v2")}
                self.model = TerramindBaseline(**model_args)

        self.init_ema(
            use_ema=use_ema,
            ema_momentum=ema_momentum,
            ema_momentum_end=ema_momentum_end,
        )

        self.save_hyperparameters(ignore=["dataset", "augment_downstream"])

    def on_fit_start(self) -> None:
        """Check that the views of the phase are at the image sizes."""
        super().on_fit_start()
        ssl_phase = self.trainer.ssl_phase
        image_sizes = {
            name_mod: mod.image_size for name_mod, mod in self.dataset.inputs.items()
        }
        augments = self.augment[ssl_phase].values()
        if any(augment.sizes != image_sizes for augment in augments):
            msg = "Baselines need views at the image sizes (fixed grid sizes)."
            raise ValueError(msg)

    def base_param_groups(self, lr: float) -> list[dict]:
        """Param groups with layer-wise lr decay, if `lw_decay` is set."""
        lw_decay = self.trainer.opt.lw_decay
        if lw_decay is None:
            return super().base_param_groups(lr)
        return self.model.grouped_parameters(lr, rate_decay=lw_decay)
