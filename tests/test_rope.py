import pytest
import torch

from ssl_models.layers.rope import Rope, apply_rope


def test_grid_coords():
    coords = Rope.grid_coords(4, 2)
    assert coords.shape == (8, 2)
    assert coords.min() > -1 and coords.max() < 1
    # row-major: second token is same row, next column
    assert coords[0, 0] == coords[1, 0]
    assert coords[0, 1] < coords[1, 1]
    # grids of different resolution covering the same extent share their center
    assert torch.allclose(Rope.grid_coords(3, 3)[4], Rope.grid_coords(1, 1)[0])


def test_rope_shape():
    rope = Rope(head_dim=64).eval()(batch_size=3, num_dates=2, grid_size=5)
    assert rope.shape == (3, 2, 25, 128)
    assert torch.equal(rope, rope[:1, :1].expand_as(rope))


def test_rope_relative():
    """q.k after RoPE only depends on the coordinate differences."""
    torch.manual_seed(0)
    rope = Rope(head_dim=32).eval()
    q, k = torch.randn(1, 1, 9, 32), torch.randn(1, 1, 9, 32)

    def logits(augment=None):
        sincos = rope(1, 1, grid_size=3, augment=augment).flatten(1, 2)
        return apply_rope(q, sincos) @ apply_rope(k, sincos).transpose(-1, -2)

    shift = (torch.tensor([0.4, -0.3]), torch.ones(2))
    scale = (torch.zeros(2), torch.tensor([1.5, 0.8]))
    assert torch.allclose(logits(), logits(shift), atol=1e-4)
    assert not torch.allclose(logits(), logits(scale), atol=1e-3)


def test_rope_augment_train_only():
    rope = Rope(head_dim=32, shift_coords=0.5, jitter_coords=2.0, rescale_coords=2.0)
    rope.eval()
    assert rope.sample_augment() is None
    rope.train()
    shift, scale = rope.sample_augment()
    assert shift.shape == scale.shape == (2,)
    assert (shift.abs() <= 0.5).all()
    assert ((scale >= 1 / 4) & (scale <= 4)).all()
    assert not torch.equal(rope(1, 1, 4, augment=(shift, scale)), rope(1, 1, 4))


def test_rope_invalid_head_dim():
    with pytest.raises(ValueError):
        Rope(head_dim=30)


def test_apply_rope_rotation():
    """RoPE preserves the norm of each head vector, (sin, cos) = (0, 1) is the
    identity (used for the registers)."""
    torch.manual_seed(0)
    x = torch.randn(2, 4, 9, 16)
    rope = Rope(head_dim=16).eval()(batch_size=2, num_dates=1, grid_size=3)
    out = apply_rope(x, rope.flatten(1, 2))
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert not torch.allclose(out, x)
    identity = torch.cat([torch.zeros(9, 16), torch.ones(9, 16)], dim=-1)
    assert torch.equal(apply_rope(x, identity), x)
