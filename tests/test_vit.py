import itertools

import pytest
import torch

from ssl_models.layers.rope import Rope
from ssl_models.layers.vit import Attention, DropPath, SwiGLUFFN, Transformer


def test_attention_mask():
    """Masked tokens have no influence on kept tokens."""
    torch.manual_seed(0)
    attn = Attention(dim=32, heads=4).eval()
    x = torch.randn(2, 6, 32)
    mask = torch.tensor([[True] * 4 + [False] * 2, [True] * 6])
    out = attn(x, attn_mask=mask)
    x_mod = x.clone()
    x_mod[0, 4:] = torch.randn(2, 32)
    out_mod = attn(x_mod, attn_mask=mask)
    assert torch.allclose(out[0, :4], out_mod[0, :4], atol=1e-6)
    assert torch.allclose(out[1], out_mod[1], atol=1e-6)


def test_swiglu_hidden_dim():
    ffn = SwiGLUFFN(dim=64, hidden_dim=256)
    assert ffn.w3.in_features % 8 == 0
    assert ffn(torch.randn(2, 3, 64)).shape == (2, 3, 64)


def test_drop_path():
    drop = DropPath(0.5)
    x = torch.ones(1000, 4)
    drop.eval()
    assert torch.equal(drop(x), x)
    drop.train()
    out = drop(x)
    assert set(out.unique().tolist()) <= {0.0, 2.0}
    assert 0.3 < (out == 0).float().mean() < 0.7


@pytest.mark.parametrize(
    "ffn, norm, layerscale_init",
    itertools.product(("mlp", "swiglu"), ("layernorm", "rmsnorm"), (1e-5, None)),
)
def test_transformer(ffn, norm, layerscale_init):
    torch.manual_seed(0)
    dim, heads, num_dates, grid_size = 64, 4, 2, 3
    model = Transformer(
        dim=dim,
        depth=2,
        heads=heads,
        ffn=ffn,
        norm=norm,
        layerscale_init=layerscale_init,
        drop_path=0.1,
    )
    rope = Rope(head_dim=dim // heads)(2, num_dates, grid_size).flatten(1, 2)
    x = torch.randn(2, num_dates * grid_size**2, dim, requires_grad=True)
    mask = torch.ones(2, num_dates * grid_size**2, dtype=torch.bool)
    mask[0, -3:] = False
    out = model(x, rope, mask)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
