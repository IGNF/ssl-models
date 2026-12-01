"""COSIA-Histo dataset module."""

from copy import copy
from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np

from ssl_models.conf.dataset.utils import DatasetConfig
from ssl_models.dataset.dataset import GenericDataset
from ssl_models.dataset.utils import strs_datetimes

# Accepted spellings of the splits in the split table.
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}
RGB_NUM_BANDS = 3


class COSIAHistoDataset(GenericDataset):
    """COSIA-Histo dataset based on modality and split GeoPackage tables."""

    def __init__(
        self,
        dataset: DatasetConfig,
        root_dir: Path,
        stage: Literal["train", "val", "test"],
        use_transform: bool,
        random_dates: bool,
        random_crop: bool,
        ssl_phase: Literal["pretrain", "probe", "finetune"],
        **kwargs,  # noqa: ARG002, ANN003
    ) -> None:
        super().__init__(
            dataset=dataset,
            stage=stage,
            use_transform=use_transform,
            random_dates=random_dates,
            random_crop=random_crop,
        )
        self.ssl_phase = ssl_phase

        if self.ssl_phase == "pretrain":
            # Targets are unused in pretraining and may be missing for some patches.
            self.dataset = copy(dataset)
            self.dataset.rasters = {
                name_mod: mod
                for name_mod, mod in dataset.rasters.items()
                if name_mod not in dataset.targets
            }

        self.root_dir = Path(root_dir)
        self.gpkg_dir = (
            self.root_dir / dataset.gpkg_dir
            if dataset.gpkg_dir
            else self.root_dir
        )

        modalities = gpd.read_file(
            self._resolve_gpkg_path(dataset.modalities_gpkg),
            engine="pyogrio",
            use_arrow=True,
        )
        split = gpd.read_file(
            self._resolve_gpkg_path(dataset.split_gpkg),
            engine="pyogrio",
            use_arrow=True,
        )

        required_cols = [dataset.fid_col, dataset.target_path_col]
        rgb_col = dataset.rgb_path_col
        pan_col = dataset.pan_path_col

        if "rgb" in dataset.filter_inputs:
            required_cols.append(rgb_col)
        if "pan" in dataset.filter_inputs:
            if pan_col is not None:
                required_cols.append(pan_col)
            elif "rgb" not in dataset.filter_inputs:
                msg = "A PAN fallback requires RGB data in filter_inputs."
                raise ValueError(msg)
            else:
                required_cols.append(rgb_col)

        self._check_required_cols(
            modalities,
            list(dict.fromkeys(required_cols)),
            table_name="modalities",
        )
        self._check_required_cols(
            split,
            [dataset.fid_col, dataset.split_col],
            table_name="split",
        )

        data = modalities.merge(
            split[[dataset.fid_col, dataset.split_col]],
            on=dataset.fid_col,
            how="inner",
        )
        splits = data[dataset.split_col].astype(str).str.strip().str.lower()
        data = data.loc[splits.replace(SPLIT_ALIASES) == stage]

        rgb_paths = data[rgb_col].tolist()
        self.rgb_paths = rgb_paths if "rgb" in dataset.filter_inputs else None
        self.pan_paths = (
            data[pan_col].tolist()
            if pan_col is not None and "pan" in dataset.filter_inputs
            else ([None] * len(data) if "pan" in dataset.filter_inputs else None)
        )
        self.target_paths = data[dataset.target_path_col].tolist()
        self.base_length = len(data)
        self.repeats = dataset.repeats

        self.default_dates = strs_datetimes(
            [dataset.default_date],
            fmt=dataset.default_date_fmt,
        )

        self.raw_missing = dataset.cosia.missing_val
        self.class_remap_luts = {
            name_target: np.array(remap, dtype=np.int64)
            for name_target, remap in dataset.class_remaps.items()
            if name_target in dataset.targets
        }
        self.target_missing = {
            name_target: target.missing_val
            for name_target, target in dataset.targets.items()
        }
        for name_target, lut in self.class_remap_luts.items():
            lut[lut == -1] = self.target_missing[name_target]

    def build_meta(self, idx: int) -> dict:
        """Return paths and dates of each modality.

        Args:
        ----
            idx: Index of the sample.

        Returns:
        -------
            A dictionary containing paths and dates of each modality.

        """
        meta = {}
        if self.rgb_paths is not None:
            meta["rgb_path"] = self._resolve_raster_path(self.rgb_paths[idx])
            meta["rgb_dates"] = self.default_dates
        if self.pan_paths is not None:
            pan_path = self.pan_paths[idx]
            pan_missing = pan_path is None
            if isinstance(pan_path, (float, np.floating)):
                pan_missing = pan_missing or np.isnan(pan_path)

            if pan_missing:
                meta["pan_fallback"] = True
                if self.rgb_paths is None:
                    msg = "A PAN fallback requires RGB data."
                    raise ValueError(msg)
                pan_path = self._resolve_raster_path(self.rgb_paths[idx])
            else:
                try:
                    pan_path = self._resolve_raster_path(pan_path)
                    meta["pan_fallback"] = False
                except (TypeError, ValueError):
                    meta["pan_fallback"] = True
                    if self.rgb_paths is None:
                        msg = "A PAN fallback requires RGB data."
                        raise ValueError(msg) from None
                    pan_path = self._resolve_raster_path(self.rgb_paths[idx])
            meta["pan_path"] = pan_path
            meta["pan_dates"] = self.default_dates

        target_path = self.target_paths[idx]
        # Unannotated patches have no label path.
        if self.ssl_phase != "pretrain" and isinstance(target_path, str):
            target_path = self._resolve_raster_path(target_path)
            for name_target in self.dataset.targets:
                meta[f"{name_target}_path"] = target_path
                meta[f"{name_target}_dates"] = self.default_dates

        return meta

    def postprocess(
        self,
        inputs: dict[str, np.ndarray],
        meta: dict,
        idx: int,  # noqa: ARG002
    ) -> dict[str, np.ndarray]:
        """Remap classes and set reference date."""
        for name_target, lut in self.class_remap_luts.items():
            if name_target not in inputs:
                continue

            mask = inputs[name_target]
            target_missing = self.target_missing[name_target]
            remapped = np.full(mask.size, target_missing, dtype=np.int64)
            mask_flat = mask.ravel()

            valid = mask_flat != self.raw_missing
            raw = mask_flat[valid]
            in_range = (raw >= 0) & (raw < lut.size)
            remapped_valid = remapped[valid]
            remapped_valid[in_range] = lut[raw[in_range].astype(np.int64)]
            remapped[valid] = remapped_valid

            mask[...] = remapped.reshape(mask.shape)

        inputs["ref_date"] = meta.get(
            "rgb_dates",
            meta.get("pan_dates", self.default_dates),
        )

        if meta.get("pan_fallback", False) and "pan" in inputs:
            rgb = inputs["rgb"]
            if rgb.shape[1] != RGB_NUM_BANDS:
                msg = (
                    f"PAN RGB fallback expects {RGB_NUM_BANDS} RGB bands, "
                    f"got {rgb.shape[1]}."
                )
                raise ValueError(msg)
            weights = np.array([0.2126, 0.7152, 0.0722], dtype=rgb.dtype)
            inputs["pan"] = np.average(rgb, axis=1, weights=weights)[:, None]

        return inputs

    def _resolve_gpkg_path(self, gpkg_name: str) -> Path:
        path = Path(gpkg_name).with_suffix(".gpkg")
        return path if path.is_absolute() else self.gpkg_dir / path

    def _resolve_raster_path(self, path_value: str | Path) -> Path:
        path = Path(path_value)
        if path.is_absolute():
            candidates = [path]
        else:
            candidates = [self.root_dir / path, self.gpkg_dir / path]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        msg = f"Raster path {path} not found. Tried: {[str(c) for c in candidates]}."
        raise ValueError(msg)

    @staticmethod
    def _check_required_cols(
        table: gpd.GeoDataFrame,
        required_cols: list[str],
        table_name: str,
    ) -> None:
        missing_cols = [col for col in required_cols if col not in table.columns]
        if missing_cols:
            msg = f"Missing columns {missing_cols} in {table_name} table."
            raise ValueError(msg)
