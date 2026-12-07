"""Geo-aligned multi-modal augmentation, on GPU, shared by all models.

An `Augment` makes the views of one type (e.g. the DINO global or local views,
the downstream base or high-res views), at view sizes of `size_ratio` times the
image sizes. All modalities of a sample cover the same extent. For each view, a
single box is sampled in normalized coordinates and every modality is cropped
with that box (`affine_grid` + `grid_sample`), then resampled to its view size.
Without crop, modalities are simply resized. Flips and transposition are drawn
per sample and view, and shared by all modalities, dates and raster targets of
the view. Elevation is then rescaled, and brightness/contrast jitter and blur are
applied to the inputs. The extent of each view (its box size as a fraction of the
image extent, per axis of the view) is given to the models, for the RoPE
coordinates.

The n views are made by repeating each sample n times (sample-major,
`out[k].unflatten(0, (B, n))`), then augmenting all rows at once: every random
draw is per row, hence per view.

Crops, jitter and blur are only applied when `random=True`, flips always (if
enabled).
"""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from ssl_models.conf.dataset.utils import DatasetConfig

REF_BLUR_SIZE = 224  # image size of reference for the blur sigma range


def view_size(
    image_size: int,
    patch_size: int,
    size_ratio: float,
    min_patches: int = 2,
) -> int:
    """View size: image_size * size_ratio, as a multiple of patch_size (at least
    `min_patches` patches, or the image size if smaller)."""
    size = round(image_size * size_ratio / patch_size) * patch_size
    return max(size, min(min_patches * patch_size, image_size))


class Augment:
    """Views of one type of multi-modal, multi-temporal batches."""

    def __init__(  # noqa: PLR0913
        self,
        dataset: DatasetConfig,
        num_views: int = 1,
        size_ratio: float = 1.0,
        scale: Sequence[float] = (1.0, 1.0),
        blur_probs: Sequence[float] = (0.0,),
        interpolate: str = "bilinear",
        flip: bool = True,
        ratio: Sequence[float] = (1.0, 1.0),
        jitter_prob: float = 0.0,
        brightness: float = 0.0,
        contrast: float = 0.0,
        blur_sigma: Sequence[float] = (0.1, 2.0),
        blur_min_size: int = 32,
    ) -> None:
        """Set up augmentation, with `Augment(dataset, **vars(transform),
        **vars(view))` (see `ssl_models.conf.augment`).

        The defaults give a single view of the full extent (resize only), with
        flips.

        Args:
            dataset: dataset config (image and patch sizes, elevation rescaling,
                targets).
            num_views: number of views per sample.
            size_ratio: view size / image size (see `view_size`).
            scale: side fraction range of the crop boxes, squared to get the area
                fraction range ([1, 1]: no crop).
            blur_probs: blur probability of each view (the last value is used for
                the remaining views).
            interpolate: interpolation mode of the inputs.
            flip: random flips and transposition.
            ratio: aspect ratio range of the crop boxes.
            jitter_prob: brightness/contrast jitter probability.
            brightness: brightness jitter amplitude (in band std).
            contrast: contrast jitter amplitude.
            blur_sigma: blur sigma range, for a view size of `REF_BLUR_SIZE`.
            blur_min_size: no blur below this view size.

        """
        self.dataset = dataset
        self.num_views = num_views
        self.scale = tuple(scale)
        self.blur_probs = tuple(blur_probs)
        self.interpolate = interpolate
        self.flip = flip
        self.ratio = tuple(ratio)
        self.jitter_prob = jitter_prob
        self.brightness = brightness
        self.contrast = contrast
        self.blur_sigma = tuple(blur_sigma)
        self.blur_min_size = blur_min_size
        self.sizes = {
            name_mod: view_size(mod.image_size, mod.patch_size, size_ratio)
            for name_mod, mod in dataset.inputs.items()
        }

    def sample_boxes(
        self,
        batch_size: int,
        scale: tuple[float, float],
        device: torch.device,
    ) -> Tensor:
        """Sample boxes as [B, 2, 3] affine matrices (output -> input coords)."""
        area = torch.empty(batch_size, device=device).uniform_(
            scale[0] ** 2, scale[1] ** 2
        )
        log_ratio = torch.empty(batch_size, device=device).uniform_(
            math.log(self.ratio[0]), math.log(self.ratio[1])
        )
        fw = (area * log_ratio.exp()).sqrt().clamp(max=1.0)
        fh = (area / log_ratio.exp()).sqrt().clamp(max=1.0)
        cx = (2 * torch.rand(batch_size, device=device) - 1) * (1 - fw)
        cy = (2 * torch.rand(batch_size, device=device) - 1) * (1 - fh)

        theta = torch.zeros(batch_size, 2, 3, device=device)
        theta[:, 0, 0], theta[:, 0, 2] = fw, cx
        theta[:, 1, 1], theta[:, 1, 2] = fh, cy
        return theta

    @staticmethod
    def crop(
        x: Tensor,
        theta: Tensor | None,
        size: tuple[int, int],
        mode: str,
    ) -> Tensor:
        """Crop [B, D, C, H, W] with boxes theta (None: full extent) to size."""
        B, D, C, _, _ = x.shape
        x = x.flatten(1, 2)
        if theta is None:
            if tuple(x.shape[-2:]) != tuple(size):
                x = F.interpolate(x, size=size, mode=mode)
            return x.unflatten(1, (D, C))

        grid = F.affine_grid(theta, (B, D * C, *size), align_corners=False)
        x = F.grid_sample(
            x.float(),
            grid,
            mode=mode,
            padding_mode="border",
            align_corners=False,
        )
        return x.unflatten(1, (D, C))

    @staticmethod
    def apply_flips(x: Tensor, flips: Tensor) -> Tensor:
        """Apply per-sample flips [B, 3] (h-flip, v-flip, transpose)."""
        x = torch.where(flips[:, 0, None, None, None, None], x.flip(-1), x)
        x = torch.where(flips[:, 1, None, None, None, None], x.flip(-2), x)
        return torch.where(
            flips[:, 2, None, None, None, None],
            x.transpose(-1, -2),
            x,
        )

    @staticmethod
    def rescale_elev(x: Tensor) -> Tensor:
        """Rescale elevation bands as differences with the first band."""
        return torch.cat([x[:, :, :1], 30 * (x[:, :, :1] - x[:, :, 1:])], dim=2)

    def jitter(self, x: Tensor) -> Tensor:
        """Brightness/contrast jitter per sample and band, shared across dates."""
        B, _, C = x.shape[:3]  # noqa: N806
        device = x.device
        active = (torch.rand(B, 1, device=device) < self.jitter_prob).float()
        contrast = torch.empty(B, C, device=device).uniform_(
            -self.contrast,
            self.contrast,
        )
        brightness = torch.empty(B, C, device=device).uniform_(
            -self.brightness,
            self.brightness,
        )
        contrast = (active * contrast)[:, None, :, None, None]
        brightness = (active * brightness)[:, None, :, None, None]

        mean = x.mean(dim=(1, 3, 4), keepdim=True)
        std = x.std(dim=(1, 3, 4), keepdim=True)
        return mean + (x - mean) * (1 + contrast) + brightness * std

    def blur(self, x: Tensor, prob: Tensor | float) -> Tensor:
        """Gaussian blur with per-sample sigma, applied with probability prob.

        `prob` is a float or a per-sample [B] tensor.
        """
        B, D, C, H, W = x.shape
        device = x.device
        blur_sigma = self.blur_sigma
        sigma_fac = H / REF_BLUR_SIZE
        sigma = torch.empty(B, device=device).uniform_(*blur_sigma) * sigma_fac
        active = torch.rand(B, device=device) < prob
        if not active.any():
            return x

        half = min(math.ceil(3 * blur_sigma[1] * sigma_fac), (H - 1) // 2)
        if half < 1:
            return x
        pos = torch.arange(-half, half + 1, device=device, dtype=x.dtype)
        kernel = torch.exp(-(pos[None] ** 2) / (2 * sigma[:, None] ** 2))
        kernel = kernel / kernel.sum(dim=1, keepdim=True)
        identity = (pos == 0).to(x.dtype).expand(B, -1)
        kernel = torch.where(active[:, None], kernel, identity)  # [B, k]
        kernel = kernel.repeat_interleave(D * C, dim=0)  # [B * D * C, k]

        y = x.reshape(1, B * D * C, H, W)
        y = F.pad(y, (half, half, 0, 0), mode="reflect")
        y = F.conv2d(y, kernel[:, None, None, :], groups=B * D * C)
        y = F.pad(y, (0, 0, half, half), mode="reflect")
        y = F.conv2d(y, kernel[:, None, :, None], groups=B * D * C)
        return y.reshape(B, D, C, H, W)

    def __call__(
        self,
        batch: dict[str, Tensor],
        random: bool = True,
    ) -> dict[str, Tensor]:
        """Make the n views of each sample, stacked sample-major ([B * n, ...]).

        All entries are first repeated n times per sample, then each row is
        augmented as one view: modalities resized/cropped to the view sizes, raster
        targets transformed like the inputs (resized by the same factor as the ref
        input, to match the outputs of the segmentation heads), other entries (dates,
        labels, ...) left as repeated. The extent of the views is added as
        "view_extent".

        Args:
            batch: modalities [B, D, C, H, W], all covering the same extent, and
                other entries (dates, targets, ...) with a leading batch dim.
            random: apply random crops, jitter and blur.

        Returns:
            Batch with the keys of the input one and "view_extent", holding the n
            views of each sample (`out[k].unflatten(0, (B, n))`): modalities
            [B * n, D, C, size, size] at the view sizes, and "view_extent" [B * n, 2]
            the (y, x) extent of the views as fractions of the image extent (in the
            axes of the views, after transposition; 1 without crop).

        """
        x_ref = batch[next(iter(self.sizes))]
        B, device = x_ref.shape[0], x_ref.device  # noqa: N806
        n = self.num_views
        if n > 1:
            batch = {k: v.repeat_interleave(n, dim=0) for k, v in batch.items()}
        blur_prob = torch.tensor(
            [self.blur_probs[min(idx, len(self.blur_probs) - 1)] for idx in range(n)],
            device=device,
        ).repeat(B)  # [B * n], view-dependent

        theta = (
            self.sample_boxes(B * n, self.scale, device=device)
            if random and self.scale != (1.0, 1.0)
            else None
        )
        flips = (
            torch.rand(B * n, 3, device=device) < 0.5  # noqa: PLR2004
            if self.flip
            else None
        )

        extent = (
            torch.stack([theta[:, 1, 1], theta[:, 0, 0]], dim=-1)
            if theta is not None
            else torch.ones(B * n, 2, device=device)
        )
        if flips is not None:  # transposition: the view axes are swapped
            extent = torch.where(flips[:, 2, None], extent.flip(-1), extent)

        views = {**batch, "view_extent": extent}  # other entries (dates, ...) repeated
        for name_mod, mod in self.dataset.inputs.items():
            size = self.sizes[name_mod]
            x = self.crop(batch[name_mod], theta, (size, size), self.interpolate)
            if flips is not None:
                x = self.apply_flips(x, flips)
            if mod.rescale_elev:
                x = self.rescale_elev(x)
            if random and self.jitter_prob:
                x = self.jitter(x)
            if random and blur_prob.any() and size >= self.blur_min_size:
                x = self.blur(x, blur_prob)
            views[name_mod] = x

        for name_target in self.dataset.targets:
            if name_target not in self.dataset.rasters:
                continue

            ref_input = self.dataset.ref_input
            size = (
                batch[name_target].shape[-1]
                * self.sizes[ref_input]
                // self.dataset.inputs[ref_input].image_size
            )
            y = self.crop(batch[name_target], theta, (size, size), "nearest")
            if flips is not None:
                y = self.apply_flips(y, flips)
            views[name_target] = y
        return views
