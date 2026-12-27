"""python -m pytest -q      (random weights, synthetic images, CPU)"""
from pathlib import Path

import numpy as np
import pytest
import torch

from fingerfm import INPUT, PATCH, FingerFM, foreground, load_gray, pool, preprocess

A, B = (Path(__file__).parent / 'examples' / f'print_{x}.png' for x in 'ab')


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    return FingerFM('random')


def test_shapes(model):
    out = model.read(A, B)
    assert {k: tuple(v.shape) for k, v in out.items()} == {'cls': (2, 384), 'descriptor': (2, 768), 'embedding': (2, 256), 'attack': (2,)}
    assert torch.allclose(out['embedding'].norm(dim=1), torch.ones(2)) and ((out['attack'] >= 0) & (out['attack'] <= 1)).all()


def test_scaling_to_500_ppi():
    g = load_gray(A)
    share = [foreground(*(t[None] for t in preprocess(x, ppi))).float().mean() for x, ppi in ((g, 500), (g.repeat(2, 0).repeat(2, 1), 1000))]
    assert abs(share[0] - share[1]) < 0.03


def test_mask_and_empty_image():
    img, valid = preprocess(load_gray(A))
    m = foreground(img[None], valid[None])
    assert m.shape == (1, (INPUT // PATCH) ** 2) and 0.2 < m.float().mean() < 0.9 and not m[0, 0]
    assert foreground(torch.ones(1, INPUT, INPUT), torch.ones(1, INPUT, INPUT, dtype=torch.bool)).all()


def test_pool_uses_the_foreground_only():
    torch.manual_seed(1)
    t, m = torch.randn(2, 50, 8), torch.rand(2, 50) > 0.4
    want = torch.stack([torch.cat([a[k].mean(0), a[k].std(0, unbiased=False)]) for a, k in zip(t, m)])
    changed = torch.where(m[..., None], t, torch.full_like(t, 99.0))
    assert torch.allclose(pool(t, m), want, atol=1e-5) and torch.allclose(pool(changed, m), want, atol=1e-5)
