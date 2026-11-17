"""Hi-UCD config."""

from dataclasses import dataclass, field

from hydra_zen import store

from ssl_models.conf.dataset.utils import (
    DatasetConfig,
    InputRasterConfig,
    PatchSizeConfig,
    TargetRasterConfig,
)
from ssl_models.dataset.hi_ucd import HiUCDDataset

HI_UCD_CLASS_NAMES = [
    "water",
    "grass",
    "building",
    "greenhouse",
    "road",
    "bridge",
    "others",
    "bare land",
    "woodland",
]


@store(group="dataset", name="hi_ucd")
@dataclass
class HiUCDConfig(DatasetConfig):  # noqa: D101
    rel_dir: str = "Hi-UCD"
    repeats: int = 1
    crop_meters: float = 512 * 0.1
    grid_pos_enc: int | None = None

    ref_input: str | None = "image_2"  # defines grid for raster targets
    log_inputs: list[str] = field(
        default_factory=lambda: ["image_1", "image_2"],
    )  # logged input modalities
    filter_inputs: list[str] = field(
        default_factory=lambda: ["image_1", "image_2"],
    )  # selected input modalities
    filter_targets: list[str] = field(
        default_factory=lambda: [
            "hi_ucd_change_detect",
            "hi_ucd_seg_1",
            "hi_ucd_seg_2",
        ],
    )  # selected target modalities

    image_1: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=512,
            patch_size=PatchSizeConfig(mae=32, mixmae=8),
            bands=3,
            norm_fac=255.0,
        ),
    )
    image_2: InputRasterConfig = field(
        default_factory=lambda: InputRasterConfig(
            image_size=512,
            patch_size=PatchSizeConfig(mae=32, mixmae=8),
            bands=3,
            norm_fac=255.0,
        ),
    )

    hi_ucd_change_detect: TargetRasterConfig = field(
        default_factory=lambda: TargetRasterConfig(
            type_target="change_detect",
            num_classes=1,
            missing_val=-1,
            bands=[[-1]],
        ),
    )
    hi_ucd_seg_1: TargetRasterConfig = field(
        default_factory=lambda: TargetRasterConfig(
            type_target="segment",
            num_classes=9,
            missing_val=-1,
            bands=[[0]],
            class_names=HI_UCD_CLASS_NAMES,
        ),
    )
    hi_ucd_seg_2: TargetRasterConfig = field(
        default_factory=lambda: TargetRasterConfig(
            type_target="segment",
            num_classes=9,
            missing_val=-1,
            bands=[[1]],
            class_names=HI_UCD_CLASS_NAMES,
        ),
    )

    def __post_init__(self) -> None:
        """Define non configurable attributes."""
        self.dataset_class = HiUCDDataset
        self.balance_pretrain = False
        self.total_meters = 512 * 0.1

        super().__post_init__(
            resolutions_meters={
                "hi_ucd_change_detect": 0.1,
                "hi_ucd_seg_1": 0.1,
                "hi_ucd_seg_2": 0.1,
                "image_1": 0.1,
                "image_2": 0.1,
            },
        )
