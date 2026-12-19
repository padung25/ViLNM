"""Các tham số mặc định của ViLNM. Có thể thay bằng YAML hoặc --set."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    annotation_file: str = "description-level/vn3k_traocau_00.json"
    img_size: tuple[int, int] = (384, 128)
    text_length: int = 77
    batch_size: int = 64
    sampler: str = "random"
    drop_last: bool = False
    img_aug: bool = True
    aug_choose_k: int = 2


SIGLIP_PRETRAIN = "google/siglip-base-patch16-256-multilingual"
SIGLIP2_PRETRAIN = "google/siglip2-base-patch16-256"
SIGLIP_TEXT_LENGTH = 64


@dataclass
class ModelConfig:
    pretrain: str = "ViT-B/16"
    stride_size: int = 16
    use_la: bool = True
    la_hidden: int = 256
    la_dim: int = 1024
    backbone: str = "clip"
    freeze_token_embedding: bool = False
    la_select_ratio: float = 1.0  # 1.0 dùng tất cả token hợp lệ


@dataclass
class NTAConfig:
    enabled: bool = True
    rate: float = 0.2
    p1: float = 0.6
    p2: float = 0.8
    bootstrap: str = "unmodified_first_epoch"
    refresh_max_age: int = 5


@dataclass
class LossConfig:
    temperature: float = 0.02
    ndf_variant: str = "cada_paper"
    use_jii: bool = True
    lambda_intra: float = 0.1
    branch_reduction: str = "sum"
    id_weight: float = 1.0


@dataclass
class SolverConfig:
    num_epoch: int = 60
    optimizer: str = "Adam"
    lr: float = 1e-5
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-3
    weight_decay: float = 4e-5
    bias_lr_factor: float = 2.0
    weight_decay_bias: float = 0.0
    classifier_lr_factor: float = 5.0
    la_lr_factor: float = 5.0
    warmup_epochs: int = 5
    warmup_factor: float = 0.1
    target_lr: float = 0.0
    precision: str = "amp_fp16"


@dataclass
class EvalConfig:
    checkpoint: str = "final"
    alpha: float = 0.25
    beta: float = 0.75


@dataclass
class RuntimeConfig:
    data_root: str = "data"
    output_dir: str = "runs"
    clip_cache: str = "~/.cache/clip"
    weights_path: str = ""  # Tệp .pt của CLIP hoặc thư mục trọng số SigLIP
    num_workers: int = 2
    eval_batch_size: int = 64


@dataclass
class Config:
    name: str = "vilnm_clean"
    protocol: str = "fixed_final_60"
    seed: int = 1
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    nta: NTAConfig = field(default_factory=NTAConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def update_config(cfg, values):
    """Cập nhật các tham số có trong YAML hoặc config.json."""
    for key, value in values.items():
        current = vars(cfg)[key]
        if isinstance(value, dict):
            update_config(current, value)
        elif isinstance(current, tuple):
            setattr(cfg, key, tuple(value))
        elif isinstance(current, float):
            setattr(cfg, key, float(value))
        else:
            setattr(cfg, key, value)


def load_config(path=None, overrides=None, raw=None):
    cfg = Config()
    if path:
        path = Path(path)
        with path.open(encoding="utf-8") as f:
            values = yaml.safe_load(f) or {}

        # Đọc cấu hình chung trước rồi ghi đè các tham số của thí nghiệm.
        base = values.pop("_base_", None)
        if base:
            cfg = load_config(path.parent / base)
        update_config(cfg, values)

    if raw:
        update_config(cfg, raw)

    # Ví dụ --set seed=1 data.batch_size=32 nta.enabled=false
    for item in overrides or []:
        key, value = item.split("=", 1)
        if "." in key:
            section, key = key.split(".", 1)
            target = vars(cfg)[section]
        else:
            target = cfg
        update_config(target, {key: yaml.safe_load(value)})
    if cfg.protocol == "fixed_final_60" and cfg.solver.num_epoch != 60:
        cfg.protocol = f"fixed_final_{cfg.solver.num_epoch}"
    return cfg


def to_dict(cfg):
    return asdict(cfg)
