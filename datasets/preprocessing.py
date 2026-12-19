"""Chọn ngẫu nhiên k phép biến đổi khác nhau theo seed từng ảnh, sau đó chuẩn hóa theo backbone."""

import random

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SIGLIP_MEAN = SIGLIP_STD = (0.5, 0.5, 0.5)
OP_NAMES = ("color_jitter", "rotation", "pad_crop", "grayscale", "hflip", "erasing")


def image_norm(backbone: str = "clip") -> tuple[tuple, tuple]:
    """(mean, std) the backbone was pretrained with."""
    return (SIGLIP_MEAN, SIGLIP_STD) if backbone == "siglip" else (CLIP_MEAN, CLIP_STD)


class TrainTransform:
    def __init__(
        self,
        img_size: tuple[int, int] = (384, 128),
        aug: bool = True,
        choose_k: int = 2,
        mean: tuple = CLIP_MEAN,
        std: tuple = CLIP_STD,
    ):
        height, width = img_size
        self.aug, self.choose_k = aug, choose_k
        self.resize = T.Resize((height, width))
        self.pil_ops = [
            T.ColorJitter(0.1, 0.1, 0.1, 0),
            T.RandomRotation(15),
            T.Compose([T.Pad(10), T.RandomCrop((height, width))]),
            T.Grayscale(num_output_channels=3),
            TF.hflip,
        ]
        self.erasing = T.RandomErasing(p=1.0, scale=(0.10, 0.20), ratio=(0.3, 3.3), value=list(mean))
        self.normalize = T.Normalize(mean, std)

    def choose_ops(self, seed: int):
        if not self.aug or self.choose_k == 0:
            return []
        return sorted(random.Random(seed).sample(range(len(OP_NAMES)), self.choose_k))

    def __call__(self, img, seed: int) -> torch.Tensor:
        img = self.resize(img)
        chosen = self.choose_ops(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for i in chosen:
                if i < 5:
                    img = self.pil_ops[i](img)
            x = TF.to_tensor(img)
            if 5 in chosen:
                x = self.erasing(x)
        return self.normalize(x)


def build_eval_transform(
    img_size: tuple[int, int] = (384, 128), mean: tuple = CLIP_MEAN, std: tuple = CLIP_STD
):
    return T.Compose([T.Resize(img_size), T.ToTensor(), T.Normalize(mean, std)])
