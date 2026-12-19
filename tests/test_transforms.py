import torch
from PIL import Image

from datasets.preprocessing import OP_NAMES, TrainTransform, build_eval_transform


def _img():
    return Image.new("RGB", (136, 358), (120, 60, 30))


def test_two_distinct_ops_in_canonical_order():
    tf = TrainTransform((384, 128))
    for seed in range(50):
        ops = tf.choose_ops(seed)
        assert len(ops) == 2 and ops[0] < ops[1] and all(0 <= o < len(OP_NAMES) for o in ops)
    counts = [0] * 6
    for seed in range(3000):
        for o in tf.choose_ops(seed):
            counts[o] += 1
    assert all(abs(c / 3000 - 1 / 3) < 0.04 for c in counts)  # each op chosen with probability 2/6


def test_same_seed_same_output_regardless_of_global_rng():
    tf = TrainTransform((384, 128))
    a = tf(_img(), seed=123)
    torch.manual_seed(999)
    torch.rand(10)
    b = tf(_img(), seed=123)
    assert a.shape == (3, 384, 128) and torch.equal(a, b)


def test_transform_does_not_consume_global_rng():
    tf = TrainTransform((384, 128))
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    tf(_img(), seed=7)
    assert torch.equal(torch.rand(3), expected)


def test_no_aug_is_resize_and_normalize_only():
    plain = TrainTransform((384, 128), aug=False)
    assert torch.equal(plain(_img(), 1), build_eval_transform((384, 128))(_img()))
