from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ssl_models.train.augment import Augment, view_size


def fake_dataset(sizes, targets=(), rescale_elev=(), patch_size=2):
    """Minimal dataset config: inputs {name: image size} (the first one being the ref
    input), raster targets."""
    inputs = {
        name: SimpleNamespace(
            image_size=size,
            patch_size=patch_size,
            rescale_elev=name in rescale_elev,
        )
        for name, size in sizes.items()
    }
    targets = {name: SimpleNamespace() for name in targets}
    return SimpleNamespace(
        inputs=inputs,
        targets=targets,
        rasters={**inputs, **targets},
        ref_input=next(iter(inputs), None),
    )


def coordinate_batch(sizes, batch_size=3, num_dates=2):
    """Each modality holds its normalized x / y coordinates as two bands."""
    batch = {}
    for name_mod, size in sizes.items():
        c = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2 - 1
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        batch[name_mod] = torch.stack([xx, yy])[None, None].repeat(
            batch_size, num_dates, 1, 1, 1
        )
    return batch


def test_view_size():
    assert view_size(300, 20, 112 / 256) == 140  # multiple of the patch size
    assert view_size(6, 2, 112 / 256) == 4  # at least 2 patches
    assert view_size(2, 2, 112 / 256) == 2  # or the image size if smaller
    assert view_size(16, 2, 3) == 48
    # image size kept as is for a ratio of 1 (baselines have their own patch sizes)
    assert view_size(224, 20, 1.0) == 224


@pytest.mark.parametrize(
    "size_ratio, scale, sizes",
    [
        (1.0, [0.57, 1.0], {"high": 150, "low": 6}),
        (0.4, [0.22, 0.57], {"high": 60, "low": 4}),
    ],
)
def test_crops_aligned_across_modalities(size_ratio, scale, sizes):
    """The same box is applied to all modalities, whatever their size."""
    torch.manual_seed(0)
    augment = Augment(
        fake_dataset({"high": 150, "low": 6}),
        num_views=2,
        size_ratio=size_ratio,
        scale=scale,
        ratio=[3 / 4, 4 / 3],
    )
    out = augment(coordinate_batch({"high": 300, "low": 30}))
    high, low = out["high"], out["low"]
    # 2 views of 3 samples, stacked along the batch dimension
    assert high.shape == (2 * 3, 2, 2, sizes["high"], sizes["high"])
    assert low.shape == (2 * 3, 2, 2, sizes["low"], sizes["low"])
    high_pooled = F.adaptive_avg_pool2d(high.flatten(1, 2), low.shape[-1])
    # flips / transposition consistent, coordinates match up to resampling
    assert torch.allclose(high_pooled, low.flatten(1, 2), atol=0.1)
    # dates are augmented consistently
    assert torch.equal(high[:, 0], high[:, 1])


def test_views_stacked_sample_major():
    """Views are stacked sample-major, other entries repeated per view."""
    torch.manual_seed(0)
    augment = Augment(fake_dataset({"a": 16}), num_views=3, scale=[0.55, 1.0])
    batch = coordinate_batch({"a": 32}, batch_size=2)
    batch["a_dates"] = torch.arange(2 * 2 * 3).reshape(2, 2, 3)
    out = augment(batch)

    assert out["a"].shape == (2 * 3, 2, 2, 16, 16)
    dates = out["a_dates"].unflatten(0, (2, 3))
    for idx in range(3):
        assert torch.equal(dates[:, idx], batch["a_dates"])
    # different random boxes for the views of a same sample
    views = out["a"].unflatten(0, (2, 3))
    assert not torch.equal(views[0, 0], views[0, 1])


def test_crop_scale():
    torch.manual_seed(0)
    augment = Augment(fake_dataset({}), ratio=[3 / 4, 4 / 3])
    theta = augment.sample_boxes(1000, (0.2, 0.6), "cpu")
    # side fractions, squared to get the area fractions
    area = theta[:, 0, 0] * theta[:, 1, 1]
    assert area.min() >= 0.2**2 - 1e-6 and area.max() <= 0.6**2 + 1e-6
    # boxes stay inside the image
    assert (theta[:, 0, 2].abs() + theta[:, 0, 0] <= 1 + 1e-6).all()
    assert (theta[:, 1, 2].abs() + theta[:, 1, 1] <= 1 + 1e-6).all()


def test_jitter_blur():
    torch.manual_seed(0)
    augment = Augment(fake_dataset({}), jitter_prob=1.0, brightness=0.2, contrast=0.2)
    x = torch.rand(4, 2, 3, 64, 64)
    assert augment.jitter(x).shape == x.shape
    blurred = augment.blur(x, prob=1.0)
    assert blurred.shape == x.shape
    assert blurred.std() < x.std()
    assert torch.equal(augment.blur(x, prob=0.0), x)


@pytest.mark.parametrize("interpolate", ("nearest", "bilinear"))
@pytest.mark.parametrize("random", (True, False))
def test_default_view_is_resize(interpolate, random):
    """Without flips, the default (single) view is a plain resize."""
    augment = Augment(fake_dataset({"a": 10}), interpolate=interpolate, flip=False)
    batch = {"a": torch.rand(2, 3, 4, 20, 20), "a_dates": torch.zeros(2, 3, 3)}
    out = augment(batch, random=random)
    expected = F.interpolate(batch["a"].flatten(0, 1), size=10, mode=interpolate)
    assert torch.allclose(out["a"], expected.unflatten(0, (2, 3)), atol=1e-6)
    assert out["a_dates"] is batch["a_dates"]  # other keys kept


def test_view_not_random():
    """random=False: no crop, jitter or blur, even if configured."""
    augment = Augment(
        fake_dataset({"a": 64}),
        flip=False,
        jitter_prob=1.0,
        brightness=0.2,
        contrast=0.2,
        scale=[0.3, 0.7],
        blur_probs=[1.0],
    )
    batch = {"a": torch.rand(2, 1, 3, 64, 64)}
    out = augment(batch, random=False)
    assert torch.equal(out["a"], batch["a"])


def test_view_targets_aligned():
    """Raster targets get the same crop and flips as the inputs."""
    torch.manual_seed(0)
    augment = Augment(fake_dataset({"img": 16}, targets=("seg",)), scale=[0.55, 1.0])
    batch = coordinate_batch({"img": 64, "seg": 32}, num_dates=1)
    out = augment(batch, random=True)

    assert out["seg"].shape == batch["seg"].shape  # targets keep their size
    seg = F.adaptive_avg_pool2d(out["seg"].flatten(1, 2), 16)
    assert torch.allclose(seg, out["img"].flatten(1, 2), atol=0.15)
    assert not torch.equal(out["seg"], batch["seg"])  # actually transformed


def test_rescale_elev():
    augment = Augment(
        fake_dataset({"dem": 8, "rgb": 8}, rescale_elev=("dem",)), flip=False
    )
    batch = {"dem": torch.rand(2, 1, 2, 8, 8), "rgb": torch.rand(2, 1, 3, 8, 8)}
    out = augment(batch, random=False)
    dem = batch["dem"]
    assert torch.equal(out["dem"][:, :, :1], dem[:, :, :1])
    assert torch.allclose(out["dem"][:, :, 1:], 30 * (dem[:, :, :1] - dem[:, :, 1:]))
    assert torch.equal(out["rgb"], batch["rgb"])


@pytest.mark.parametrize("random", (True, False))
@pytest.mark.parametrize("size_ratio, size_img, size_seg", [(0.5, 8, 16), (2, 32, 64)])
def test_view_targets_resized(size_ratio, size_img, size_seg, random):
    """Raster targets are resized by the same factor as the ref input, keeping their
    classes and dtype."""
    torch.manual_seed(0)
    augment = Augment(
        fake_dataset({"img": 16}, targets=("seg",)),
        num_views=3,
        size_ratio=size_ratio,
        scale=[0.5, 1.0],
    )
    batch = {
        "img": torch.rand(2, 1, 3, 32, 32),
        "img_dates": torch.zeros(2, 1, 3),
        "seg": torch.randint(-1, 5, (2, 1, 1, 32, 32)),
    }
    out = augment(batch, random=random)

    assert set(out) == set(batch)
    assert out["img"].shape == (3 * 2, 1, 3, size_img, size_img)
    assert out["img_dates"].shape == (3 * 2, 1, 3)
    assert out["seg"].shape == (3 * 2, 1, 1, size_seg, size_seg)
    assert out["seg"].dtype == batch["seg"].dtype
    assert set(out["seg"].unique().tolist()) <= set(range(-1, 5))
