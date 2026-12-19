"""Chuẩn bị batch cho train và hai tập ảnh, câu khi đánh giá."""

from torch.utils.data import DataLoader

from datasets.bases import (
    EpochPermutationSampler,
    GalleryDataset,
    QueryDataset,
    TrainDataset,
)
from datasets.preprocessing import TrainTransform, build_eval_transform, image_norm
from model.nta import NTAParams


def build_train_dataset(cfg, samples, model):
    fmt = model.text_format
    nta = None
    if cfg.nta.enabled:
        nta = NTAParams(
            rate=cfg.nta.rate,
            p1=cfg.nta.p1,
            p2=cfg.nta.p2,
            refresh_max_age=cfg.nta.refresh_max_age,
            mask_id=fmt.mask_id,
            replace_low=fmt.replace_low,
            replace_high=fmt.replace_high,
        )

    transform = TrainTransform(
        cfg.data.img_size, cfg.data.img_aug, cfg.data.aug_choose_k, *image_norm(cfg.model.backbone)
    )
    return TrainDataset(samples, transform, fmt, cfg.seed, nta, encode=model.encode_caption)


def build_train_loader(cfg, dataset, epoch, cache, device):
    # Mỗi worker chỉ đọc điểm nhiễu của epoch trước.
    if cache is None:
        dataset.set_epoch(epoch)
    else:
        cache.begin_epoch()
        dataset.set_epoch(epoch, cache.read_raw, cache.read_last)

    return DataLoader(
        dataset,
        batch_size=cfg.data.batch_size,
        sampler=EpochPermutationSampler(len(dataset), cfg.seed, epoch),
        num_workers=cfg.runtime.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=cfg.data.drop_last,
    )


def build_eval_loaders(cfg, data, model):
    transform = build_eval_transform(cfg.data.img_size, *image_norm(cfg.model.backbone))
    gallery = GalleryDataset(data.gallery_paths, data.gallery_ids, transform)
    queries = QueryDataset(data.query_captions, data.query_ids, model.text_format, model.encode_caption)
    batch_size = cfg.runtime.eval_batch_size
    workers = cfg.runtime.num_workers
    return (
        DataLoader(gallery, batch_size=batch_size, num_workers=workers),
        DataLoader(queries, batch_size=batch_size, num_workers=workers),
    )
