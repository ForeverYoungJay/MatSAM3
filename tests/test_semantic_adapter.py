import torch

from matsam3 import MaterialsSemanticAdapter


def test_semantic_adapter_preserves_shapes_and_padding():
    adapter = MaterialsSemanticAdapter(material_dim=12, sam_dim=8)
    tokens = torch.randn(4, 2, 8)
    material = torch.randn(2, 12)
    padding = torch.tensor([[False, False, True, True], [False, False, False, True]])
    output = adapter(tokens, material, padding)
    assert output.shape == tokens.shape
    valid = (~padding).transpose(0, 1).unsqueeze(-1).expand_as(tokens)
    assert torch.equal(output[~valid], tokens[~valid])


def test_semantic_adapter_has_trainable_signal():
    adapter = MaterialsSemanticAdapter(material_dim=12, sam_dim=8)
    tokens = torch.randn(4, 2, 8)
    material = torch.randn(2, 12)
    adapter(tokens, material).square().mean().backward()
    assert adapter.adapter[0].weight.grad is not None
    assert adapter.gate.weight.grad is not None
