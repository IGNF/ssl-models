"""FLAIR config."""

from dataclasses import dataclass, field

from hydra_zen import store

from ssl_models.conf.dataset.utils import (
    DatasetConfig,
    InputRasterConfig,
    PatchSizeConfig,
    TargetRasterConfig,
)
from ssl_models.dataset.flair import FLAIRDataset


@store(group="dataset", name="flair")
@dataclass
class FLAIRConfig(DatasetConfig):  # noqa: D101
    rel_dir: str = "FLAIR-HUB"
    csv_dir: str | None = None
    version: str | None = None
    s2_l3a: bool = False
    balance_pretrain: bool = False
    val_pretrain: bool = True
    test_pretrain: bool = False
    filter_percent: int | None = None
    repeats: int = 1
    crop_meters: float = 102.4
    grid_pos_enc: int | None = 160

    ref_input: str | None = "aerial"  # defines grid for raster targets
    log_inputs: list[str] = field(
        default_factory=lambda: [
            "aerial",
            "spot",
        ],
    )  # logged input modalities

    filter_inputs: list[str] = field(
        default_factory=lambda: [
            "aerial",
            "dem",
            "s2",
            "s1_asc",
            "s1_des",
        ],
    )  # selected input modalities
    filter_targets: list[str] = field(
        default_factory=lambda: ["cosia"],
    )  # selected target modalities

    aerial: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=512,
            patch_size=PatchSizeConfig(mae=16, mixmae=4),
            bands=[[3, 0, 1, 2]],
            norm_bands=[1, 3],
            norm_fac=255.0,
        ),
    )
    dem: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=512,
            patch_size=PatchSizeConfig(mae=32, mixmae=8),
            bands=2,
            norm_fac=1000.0,
            rescale_elev=True,
        ),
    )
    spot: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=128,
            patch_size=PatchSizeConfig(mae=16, mixmae=1),
            bands=3,
            norm_fac=2000.0,
        ),
    )
    s2: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=10,
            patch_size=PatchSizeConfig(mae=2, mixmae=1),
            bands=10,
            norm_bands=[4, 4, 2],
            num_dates=16,
            mask_threshold=0.0,
            norm_fac=5000.0,
        ),
    )
    s1_asc: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=10,
            patch_size=PatchSizeConfig(mae=2, mixmae=1),
            bands=2,
            norm_bands=[1, 1],
            num_dates=4,
            norm_fac=5.0,
            log_scale=True,
            name_group="sen1",
        ),
    )
    s1_des: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=10,
            patch_size=PatchSizeConfig(mae=2, mixmae=1),
            bands=2,
            norm_bands=[1, 1],
            num_dates=4,
            norm_fac=5.0,
            log_scale=True,
            name_group="sen1",
        ),
    )

    cosia: TargetRasterConfig = field(
        default_factory=lambda: TargetRasterConfig(
            type_target="segment",
            num_classes=15,
            missing_val=-1,
            bands=1,
            class_names=[
                "building",
                "greenhouse",
                "swimming pool",
                "impervious surface",
                "pervious surface",
                "bare soil",
                "water",
                "snow",
                "herbaceous vegetation",
                "agricultural land",
                "plowed land",
                "vineyard",
                "deciduous",
                "coniferous",
                "brushwood",
            ],
        ),
    )
    lpis: TargetRasterConfig = field(
        default_factory=lambda: TargetRasterConfig(
            type_target="segment",
            num_classes=74,
            missing_val=-1,
            bands=1,
        ),
    )

    def __post_init__(self) -> None:
        """Define non configurable attributes."""
        self.dataset_class = FLAIRDataset
        self.total_meters = 102.4

        super().__post_init__(
            resolutions_meters={
                "cosia": 0.2,
                "lpis": 0.2,
                "aerial": 0.2,
                "dem": 0.2,
                "spot": 1.6,
                "s2": 10.24,
                "s1_asc": 10.24,
                "s1_des": 10.24,
            },
        )
