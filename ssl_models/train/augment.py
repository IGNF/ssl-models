"""Geo-aligned multi-modal augmentation, on GPU, shared by all models.

An `Augment` makes the views of one type (e.g. the DINO global or local views,
the finetuning view), at view sizes of `size_ratio` times the image sizes. All
modalities of a sample cover the same extent. For each view, a single box is
sampled in normalized coordinates and every modality is cropped with that box
(`affine_grid` + `grid_sample`), then resampled to its view size. Without crop,
modalities are simply resized. Flips and transposition are drawn per sample and
view, and shared by all modalities, dates and raster targets of the view.
Elevation is then rescaled, and brightness/contrast jitter and blur are applied
to the inputs.

By default, the views have a fixed size, and their resolution varies with the crop
scale. With `fixed_resolution`, their resolution is fixed, and their size follows the
crop scale: it is then drawn once per batch, shared by all the views of the batch (to
stack them) and by all processes (to balance their loads).

The n views are made by repeating each sample n times (sample-major,
`out[k].unflatten(0, (B, n))`), then augmenting all rows at once: every random
draw is per row, hence per view.

The rows can finally be mixed by pairs, with CutMix or Mixup, all modalities with the
same weights. Targets are not averaged but drawn from either row, with probabilities
equal to its weights: the prediction losses being linear in the targets, they are the
same in expectation as with soft targets, and targets keep their format (class
indices, missing values).

Crops, jitter, blur and mixing are only applied when `random=True`, flips always (if
enabled).
"""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from ssl_models import RNG
from ssl_models.conf.dataset.utils import DatasetConfig

REF_BLUR_SIZE = 224  # image size of reference for the blur sigma range


def view_size(
    image_size: int,
    patch_size: int,
    size_ratio: float,
    min_patches: int = 2,
) -> int:
    """View size: the image size for a ratio of 1 (whatever the patch size, baselines
    have their own), else image_size * size_ratio as a multiple of patch_size (at
    least `min_patches` patches, or the image size if smaller)."""
    if size_ratio == 1:
        return image_size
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
        fixed_resolution: bool = False,
        blur_probs: Sequence[float] = (0.0,),
        cutmix_prob: float = 0.0,
        mixup_prob: float = 0.0,
        mixup_alpha: float = 0.2,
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
            size_ratio: view size / image size (see `view_size`), for the largest
                views if `fixed_resolution`.
            scale: side fraction range of the crop boxes, squared to get the area
                fraction range ([1, 1]: no crop).
            fixed_resolution: view sizes proportional to the side of the crop boxes,
                drawn per batch, instead of fixed view sizes. The resolution is that
                of the largest views (`size_ratio / scale[1]` that of the images).
            blur_probs: blur probability of each view (the last value is used for
                the remaining views).
            cutmix_prob: CutMix probability (see `mix`).
            mixup_prob: Mixup probability, exclusive with CutMix.
            mixup_alpha: parameter of the Beta distribution of the Mixup weights.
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
        self.blur_probs = tuple(blur_probs)
        self.cutmix_prob = cutmix_prob
        self.mixup_prob = mixup_prob
        self.mixup_alpha = mixup_alpha
        if cutmix_prob + mixup_prob > 1:
            msg = f"Got CutMix and Mixup probs {cutmix_prob} + {mixup_prob} > 1."
            raise ValueError(msg)
        self.interpolate = interpolate
        self.flip = flip
        self.ratio = tuple(ratio)
        self.jitter_prob = jitter_prob
        self.brightness = brightness
        self.contrast = contrast
        self.blur_sigma = tuple(blur_sigma)
        self.blur_min_size = blur_min_size

        # possible scales of the views, in increasing order, and their view sizes: one
        # is drawn per batch
        if fixed_resolution:
            if self.ratio != (1.0, 1.0):
                msg = f"A fixed resolution needs square crops, got ratio {self.ratio}."
                raise ValueError(msg)
            # sides relative to the largest views, by steps of one patch (finest grid)
            grid_size = max(
                view_size(mod.image_size, mod.patch_size, size_ratio) // mod.patch_size
                for mod in dataset.inputs.values()
            )
            start = max(round(scale[0] / scale[1] * grid_size), 1)
            sides = [num / grid_size for num in range(start, grid_size + 1)]
            self.scales = [(scale[1] * side,) * 2 for side in sides]
            # uniform area, as in `sample_boxes`: density of the side proportional to it
            self.scale_probs = [side / sum(sides) for side in sides]
            size_ratios = [size_ratio * side for side in sides]
        else:
            self.scales, self.scale_probs = [tuple(scale)], [1.0]
            size_ratios = [size_ratio]
        self.sizes = [
            {
                name_mod: view_size(mod.image_size, mod.patch_size, size_ratio)
                for name_mod, mod in dataset.inputs.items()
            }
            for size_ratio in size_ratios
        ]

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
                x = F.interpolate(x.float(), size=size, mode=mode)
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

    def mix(self, views: dict[str, Tensor]) -> dict[str, Tensor]:
        """Mix each row with another row of the batch, by CutMix or Mixup.

        The other row has a weight of 1 in a box and 0 elsewhere (CutMix), or a
        constant weight (Mixup). It never has the larger share, so that the entries
        that are not mixed (dates, ...) are those of the main row.
        """
        x_ref = views[next(iter(self.dataset.inputs))]
        B, device = x_ref.shape[0], x_ref.device  # noqa: N806
        other = torch.randperm(B, device=device)
        draw = torch.rand(B, device=device)
        cutmix = draw < self.cutmix_prob
        mixup = ~cutmix & (draw < self.cutmix_prob + self.mixup_prob)

        # CutMix: area uniform in [0, 1/2], as with Beta(1, 1) weights
        theta = self.sample_boxes(B, (0.0, 0.5**0.5), device=device)
        alpha = torch.full((B,), self.mixup_alpha, device=device)
        lam = torch.distributions.Beta(alpha, alpha).sample()
        lam = torch.minimum(lam, 1 - lam) * mixup

        def weights(size: int) -> Tensor:
            """Weights of the other rows [B, 1, 1, size, size]."""
            coords = (torch.arange(size, device=device) + 0.5) / size * 2 - 1
            in_x = (coords - theta[:, 0, 2, None]).abs() < theta[:, 0, 0, None]
            in_y = (coords - theta[:, 1, 2, None]).abs() < theta[:, 1, 1, None]
            box = in_y[:, :, None] & in_x[:, None, :] & cutmix[:, None, None]
            return (box + lam[:, None, None])[:, None, None]

        mixed = dict(views)
        for name_mod in self.dataset.inputs:
            x = views[name_mod]
            w = weights(x.shape[-1])
            mixed[name_mod] = (1 - w) * x + w * x[other]

        for name_target in self.dataset.targets:
            y = views[name_target]
            if name_target in self.dataset.rasters:
                w = weights(y.shape[-1])
            else:  # one label per row: share of the other row
                w = theta[:, 0, 0] * theta[:, 1, 1] * cutmix + lam
                w = w.view(-1, *[1] * (y.ndim - 1))
            mixed[name_target] = torch.where(torch.rand_like(w) < w, y[other], y)
        return mixed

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
        labels, ...) left as repeated. The views are then mixed (see `mix`), if
        enabled.

        Args:
            batch: modalities [B, D, C, H, W], all covering the same extent, and
                other entries (dates, targets, ...) with a leading batch dim.
            random: apply random crops, jitter, blur and mixing (otherwise, the full
                extent at the largest view sizes).

        Returns:
            Batch with the same keys as the input one, holding the n views of each
            sample (`out[k].unflatten(0, (B, n))`), with the modalities
            [B * n, D, C, size, size] at the view sizes.

        """
        # `RNG` has the same state on all processes
        idx = RNG.choice(len(self.sizes), p=self.scale_probs) if random else -1
        scale, sizes = self.scales[idx], self.sizes[idx]

        x_ref = batch[next(iter(sizes))]
        B, device = x_ref.shape[0], x_ref.device  # noqa: N806
        n = self.num_views
        if n > 1:
            batch = {k: v.repeat_interleave(n, dim=0) for k, v in batch.items()}
        blur_prob = torch.tensor(
            [self.blur_probs[min(idx, len(self.blur_probs) - 1)] for idx in range(n)],
            device=device,
        ).repeat(B)  # [B * n], view-dependent

        theta = (
            self.sample_boxes(B * n, scale, device=device)
            if random and scale != (1.0, 1.0)
            else None
        )
        flips = (
            torch.rand(B * n, 3, device=device) < 0.5  # noqa: PLR2004
            if self.flip
            else None
        )

        views = dict(batch)  # other entries (dates, ...) as repeated
        for name_mod, mod in self.dataset.inputs.items():
            size = sizes[name_mod]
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
                * sizes[ref_input]
                // self.dataset.inputs[ref_input].image_size
            )
            y = batch[name_target]
            y = self.crop(y, theta, (size, size), "nearest").to(y.dtype)
            if flips is not None:
                y = self.apply_flips(y, flips)
            views[name_target] = y

        if random and (self.cutmix_prob or self.mixup_prob):
            views = self.mix(views)
        return views
