import torch
from torch.utils.data import DataLoader

from datasets.bases import EpochPermutationSampler, QueryDataset, TrainDataset
from datasets.nta_state import NTACache
from datasets.preprocessing import TrainTransform
from datasets.tokenization import MASK_ID, tokenize
from datasets.vn3k import load_vn3k
from model.nta import NTAParams

PARAMS = NTAParams()


def _dataset(root, ann, nta=True):
    data = load_vn3k(root, ann)
    return TrainDataset(data.train, TrainTransform((64, 32)), 77, seed=1, nta=PARAMS if nta else None), data


def _high_noise_cache(n):
    cache = NTACache(n, 75)
    cache.read_raw[:, :] = 0.0
    cache.read_raw[:, 0] = 5.0  # first content token of every caption: q = 1
    cache.read_last[:, :] = 1
    return cache


def test_epoch_one_is_unmodified(tiny_vn3k):
    ds, data = _dataset(*tiny_vn3k)
    ds.set_epoch(1)
    for i in range(len(ds)):
        item = ds[i]
        assert torch.equal(item["caption_ids"], tokenize(data.train[i].caption))
        n = len(ds.content[i])
        assert item["is_original"][1 : 1 + n].all() and item["orig_pos"][1 : 1 + n].tolist() == list(range(n))


def test_later_epochs_apply_nta_from_snapshot(tiny_vn3k):
    ds, _ = _dataset(*tiny_vn3k)
    cache = _high_noise_cache(len(ds))
    ds.set_epoch(2, cache.read_raw, cache.read_last)
    for i in range(len(ds)):
        item = ds[i]
        survivors = item["orig_pos"][item["is_original"]].tolist()
        assert 0 not in survivors  # q = 1 token never survives unmodified


def test_no_nta_keeps_captions_in_every_epoch(tiny_vn3k):
    ds, data = _dataset(*tiny_vn3k, nta=False)
    ds.set_epoch(7)
    assert all(torch.equal(ds[i]["caption_ids"], tokenize(data.train[i].caption)) for i in range(len(ds)))


def test_replay_is_identical_for_same_epoch_sample_seed(tiny_vn3k):
    ds, _ = _dataset(*tiny_vn3k)
    cache = _high_noise_cache(len(ds))
    ds.set_epoch(3, cache.read_raw, cache.read_last)
    a, b = ds[5], ds[5]
    assert torch.equal(a["caption_ids"], b["caption_ids"]) and torch.equal(a["images"], b["images"])
    ds.set_epoch(4, cache.read_raw, cache.read_last)
    assert not torch.equal(ds[5]["images"], a["images"])


def _collect(ds, workers):
    loader = DataLoader(
        ds,
        batch_size=4,
        sampler=EpochPermutationSampler(len(ds), 1, 2),
        num_workers=workers,
        persistent_workers=False,
    )
    return [b for b in loader]


def test_same_batches_with_zero_and_two_workers(tiny_vn3k):
    ds, _ = _dataset(*tiny_vn3k)
    cache = _high_noise_cache(len(ds))
    ds.set_epoch(2, cache.read_raw, cache.read_last)
    b0, b2 = _collect(ds, 0), _collect(ds, 2)
    assert len(b0) == len(b2) == 3
    for x, y in zip(b0, b2):
        for key in ("images", "caption_ids", "orig_pos", "is_original", "index"):
            assert torch.equal(x[key], y[key]), key


def test_sampler_is_a_permutation_reseeded_per_epoch():
    a = list(EpochPermutationSampler(50, 1, 1))
    assert sorted(a) == list(range(50))
    assert a == list(EpochPermutationSampler(50, 1, 1)) and a != list(EpochPermutationSampler(50, 1, 2))


def test_query_dataset_never_applies_nta(tiny_vn3k):
    root, ann = tiny_vn3k
    data = load_vn3k(root, ann)
    q = QueryDataset(data.query_captions, data.query_ids)
    for i in range(len(q)):
        assert torch.equal(q[i][1], tokenize(data.query_captions[i]))
        assert MASK_ID not in q[i][1].tolist()
