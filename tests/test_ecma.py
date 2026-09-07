import torch

from matsam3 import ECMA, SAM3ECMABridge, masked_mean_pool


def test_masked_mean_pool():
    x = torch.tensor([[[1.0], [3.0], [100.0]]])
    m = torch.tensor([[True, True, False]])
    assert torch.allclose(masked_mean_pool(x, m), torch.tensor([[2.0]]))


def test_ecma_shapes_and_gradients():
    model = ECMA()
    text = torch.randn(2, 1, 256, requires_grad=True)
    ex = torch.randn(2, 3, 256)
    y = model(text, ex)
    assert y.shape == (2, 1, 256)
    y.mean().backward()
    assert text.grad is not None


def test_sam3_layout_bridge():
    bridge = SAM3ECMABridge()
    lang = torch.randn(5, 2, 256)
    lang_mask = torch.zeros(2, 5, dtype=torch.bool)
    ex = torch.randn(3, 2, 256)
    token, mask = bridge(lang, lang_mask, ex)
    assert token.shape == (1, 2, 256)
    assert mask.tolist() == [[False], [False]]
