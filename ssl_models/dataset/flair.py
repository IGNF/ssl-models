"""FLAIR dataset module."""

from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np

from ssl_models.conf.dataset.utils import DatasetConfig
from ssl_models.dataset.dataset import GenericDataset
from ssl_models.dataset.utils import dict_datetimes, read_csv, strs_datetimes

# sensor giving the dates of each raster, with a date per patch, or a time series
# of dates per zone (`TS_SENSORS`)
SENSORS = {
    "aerial": "aerial",
    "aerial_rlt": "aerial_rlt",
    "dem": "aerial",
    "spot": "spot",
    "s2": "s2",
    "s1_asc": "s1_asc",
    "s1_des": "s1_des",
    "cosia": "aerial",
    "lpis": "aerial",
}
TS_SENSORS = ("s2", "s1_asc", "s1_des")


class FLAIRDataset(GenericDataset):
    """FLAIR dataset."""

    def __init__(
        self,
        dataset: DatasetConfig,
        root_dir: Path,
        stage: Literal["train", "val", "test"],
        random_dates: bool,
        random_crop: bool,
        ssl_phase: Literal["pretrain", "finetune", "posttrain"],
        **kwargs,  # noqa: ARG002, ANN003
    ) -> None:
        super().__init__(
            dataset=dataset,
            stage=stage,
            random_dates=random_dates,
            random_crop=random_crop,
        )

        csv_dir = Path(dataset.csv_dir) if dataset.csv_dir else root_dir
        csv_data = read_csv(
            csv_dir=csv_dir,
            stage=stage,
            ssl_phase=ssl_phase,
            version=dataset.version,
            balance_pretrain=dataset.balance_pretrain,
            val_pretrain=dataset.val_pretrain,
            test_pretrain=dataset.test_pretrain,
            filter_percent=dataset.filter_percent,
        )

        self.root_dir = root_dir
        self.patch_ids = csv_data["patch_id"].tolist()
        self.base_length = len(self.patch_ids)
        self.repeats = dataset.repeats

        self.mod_mapping = {
            "aerial": "aerial_rgbi",
            "aerial_rlt": "aerial-rlt_pan",
            "dem": "dem_elev",
            "spot": "spot_rgbi",
            "s2": ("sentinel2-3a" if dataset.s2_l3a else "sentinel2") + "_ts",
            "s2_mask": ("sentinel2-3a" if dataset.s2_l3a else "sentinel2") + "_msk-sc",
            "s1_asc": "sentinel1-asc_ts",
            "s1_des": "sentinel1-desc_ts",
            "cosia": "aerial_label-cosia",
            "lpis": "all_label-lpis",
        }

        # dates of the rasters used, from the dates of their sensor (the aerial
        # images for the elevation and the labels), and of the aerial images for
        # the reference date: only these sensors' dates are loaded
        self.sensors = {name_mod: SENSORS[name_mod] for name_mod in dataset.rasters}
        self.dates = {}
        for name_sensor in dict.fromkeys(["aerial", *self.sensors.values()]):
            name_flair = self.mod_mapping[name_sensor].split("_")[0].upper()
            dates_path = (
                self.root_dir / "GLOBAL_ALL_MTD" / f"GLOBAL_{name_flair}_MTD_DATES.gpkg"
            )
            name_dates = "acquisition_dates" if name_sensor in TS_SENSORS else "date"
            dates_sensor = gpd.read_file(
                dates_path,
                engine="pyogrio",
                use_arrow=True,
                columns=["patch_id", name_dates],
                read_geometry=False,
            )
            keys = dates_sensor["patch_id"]
            if name_sensor in TS_SENSORS:  # one time series per zone
                keys = keys.str.split("_").str[:2].str.join("_")
            self.dates[name_sensor] = dict(zip(keys, dates_sensor[name_dates]))

        if dataset.version == "flair2":
            self.cosia_ignore = (1, 2, 7, 15, 16, 17, 18)
        else:
            self.cosia_ignore = (15, 16, 17, 18)
        self.cosia_missing = dataset.cosia.missing_val

        self.lpis_ignore = (0,)
        self.lpis_missing = dataset.lpis.missing_val

    def build_meta(self, idx: int) -> dict:
        """Return paths and dates of each modality."""
        patch_id = self.patch_ids[idx]
        domain, area, pos = patch_id.split("_")
        zone_id = f"{domain}_{area}"

        meta = {}
        for name_mod in self.mod_mapping:
            name_flair = self.mod_mapping[name_mod].upper()
            meta[f"{name_mod}_path" if name_mod != "s2_mask" else "s2_mask"] = (
                self.root_dir
                / f"{domain}_{name_flair}"
                / area
                / f"{domain}_{name_flair}_{area}_{pos}.tif"
            )

        dates = {
            name_sensor: (
                dict_datetimes(dates_sensor[zone_id], start=1)
                if name_sensor in TS_SENSORS
                else strs_datetimes([dates_sensor[patch_id]], fmt="%Y%m%d")
            )
            for name_sensor, dates_sensor in self.dates.items()
        }
        for name_mod, name_sensor in self.sensors.items():
            meta[f"{name_mod}_dates"] = dates[name_sensor]
        meta["ref_date"] = dates["aerial"]

        return meta

    def postprocess(
        self,
        inputs: dict[str, np.ndarray],
        meta: dict,
        idx: int,  # noqa: ARG002
    ) -> dict[str, np.ndarray]:
        """Mask ignored classes and set reference date."""
        for name_mod, labels_ignore, label_missing in zip(
            ["cosia", "lpis"],
            [self.cosia_ignore, self.lpis_ignore],
            [self.cosia_missing, self.lpis_missing],
        ):
            if name_mod not in inputs:
                continue
            inputs[name_mod][np.isin(inputs[name_mod], labels_ignore)] = label_missing

        inputs["ref_date"] = meta["ref_date"]

        return inputs
