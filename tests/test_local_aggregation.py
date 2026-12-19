import torch
import torch.nn.functional as F

from model.layers import LocalAggregation


def test_shapes_and_bottleneck_sizes():
    la = LocalAggregation(512, 256, 1024)
    assert la.mlp.fc1.out_features == 256 and la.mlp.fc2.out_features == 1024 and la.fc.out_features == 1024
    out = la(torch.randn(3, 5, 512), torch.ones(3, 5, dtype=torch.bool))
    assert out.shape == (3, 1024) and out.dtype == torch.float32


def test_padding_affects_neither_output_nor_bn_statistics():
    torch.manual_seed(0)
    tokens = torch.randn(2, 6, 16)
    mask = torch.tensor([[True, True, True, False, False, False], [True] * 6])
    garbage = tokens.clone()
    garbage[0, 3:] = 100.0
    la1 = LocalAggregation(16, 8, 32)
    la2 = LocalAggregation(16, 8, 32)
    la2.load_state_dict(la1.state_dict())
    out1, out2 = la1(tokens, mask), la2(garbage, mask)  # training mode: BN updates running stats
    assert torch.allclose(out1, out2)
    assert torch.allclose(la1.mlp.bn.running_mean, la2.mlp.bn.running_mean)
    assert torch.allclose(la1.mlp.bn.running_var, la2.mlp.bn.running_var)


def test_output_is_masked_max_of_mlp_plus_fc():
    torch.manual_seed(1)
    la = LocalAggregation(8, 4, 12).eval()
    tokens = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, False, True, True]])
    x = F.normalize(tokens[0, [0, 2, 3]], dim=-1)
    assert torch.allclose(la(tokens, mask)[0], (la.mlp(x) + la.fc(x)).max(dim=0).values, atol=1e-6)


def test_single_valid_token_uses_running_stats_without_nan():
    la = LocalAggregation(8, 4, 12)
    out = la(torch.randn(1, 3, 8), torch.tensor([[False, True, False]]))
    assert torch.isfinite(out).all()
    assert la.mlp.bn.num_batches_tracked.item() == 0


def test_rows_without_tokens_are_rejected():
    import pytest

    with pytest.raises(ValueError):
        LocalAggregation(8, 4, 12)(torch.randn(2, 3, 8), torch.tensor([[True, False, False], [False] * 3]))
