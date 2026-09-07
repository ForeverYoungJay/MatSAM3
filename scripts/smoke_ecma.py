"""CPU smoke test for the phase-1 ECMA adapter."""

import torch

from matsam3 import ECMA, SAM3ECMABridge


def main() -> None:
    torch.manual_seed(0)
    model = ECMA()
    text = torch.randn(2, 1, 256)
    exemplars = torch.randn(2, 3, 256)
    output = model(text, exemplars)
    assert output.shape == (2, 1, 256)
    output.square().mean().backward()
    assert any(p.grad is not None for p in model.parameters())
    print("ECMA smoke test passed:", tuple(output.shape))

    bridge = SAM3ECMABridge()
    language_features = torch.randn(7, 2, 256)
    language_mask = torch.zeros(2, 7, dtype=torch.bool)
    exemplar_features = torch.randn(3, 2, 256)
    token, token_mask = bridge(language_features, language_mask, exemplar_features)
    assert token.shape == (1, 2, 256)
    assert token_mask.shape == (2, 1)
    token.mean().backward()
    print("SAM3 bridge smoke test passed:", tuple(token.shape))


if __name__ == "__main__":
    main()
