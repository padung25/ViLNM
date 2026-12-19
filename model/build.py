"""ViLNM dùng chung backbone cho nhánh toàn cục, LA và NTA."""

import torch
from torch import nn

from datasets.tokenization import TextFormat, clip_encoder, clip_format
from model.backbone import build_clip
from model.layers import LocalAggregation
from utils.iotools import derive_seed


def last_block_attention(block: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Tính lại attention ở lớp cuối để chọn token cho thí nghiệm LA top-k."""
    with torch.no_grad():
        h = block.ln_1(x)
        mask = block.attn_mask.to(dtype=h.dtype, device=h.device) if block.attn_mask is not None else None
        return block.attn(h, h, h, need_weights=True, attn_mask=mask, average_attn_weights=True)[1].float()


def top_fraction_mask(scores: torch.Tensor, allowed: torch.Tensor, k: int) -> torch.Tensor:
    """Chỉ chọn tối đa k vị trí hợp lệ trong mỗi hàng."""
    scores = scores.masked_fill(~allowed, float("-inf"))
    index = scores.topk(min(k, scores.shape[1]), dim=1).indices
    picked = torch.zeros_like(allowed).scatter_(1, index, True)
    return picked & allowed


class ViLNM(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int,
        use_la: bool = True,
        la_hidden: int = 256,
        la_dim: int = 1024,
        init_seed: int = 1,
        backbone: str = "clip",
        text_format: TextFormat | None = None,
        la_select_ratio: float = 1.0,
    ):
        super().__init__()
        self.base_model = base_model
        self.backbone = backbone
        self.text_format = text_format or clip_format()
        self.use_la = use_la
        self.la_select_ratio = la_select_ratio
        self._block_inputs = {}
        if use_la and la_select_ratio < 1.0:
            if backbone != "clip":
                raise ValueError("la_select_ratio < 1 is implemented for the CLIP backbone only")
            for tower, transformer in (
                ("visual", base_model.visual.transformer),
                ("text", base_model.transformer),
            ):
                transformer.resblocks[-1].register_forward_pre_hook(self._keep_block_input(tower))
        embed_dim = base_model.text_projection.shape[1] if backbone == "clip" else base_model.embed_dim

        # Dùng seed riêng để khi tắt LA, classifier vẫn khởi tạo như cũ.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive_seed(init_seed, "init", "classifier"))
            self.classifier = nn.Linear(embed_dim, num_classes)
            nn.init.normal_(self.classifier.weight, std=0.001)
            nn.init.zeros_(self.classifier.bias)
        if use_la:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(derive_seed(init_seed, "init", "visual_la"))
                self.visual_la = LocalAggregation(embed_dim, la_hidden, la_dim)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(derive_seed(init_seed, "init", "textual_la"))
                self.textual_la = LocalAggregation(embed_dim, la_hidden, la_dim)

    def _image_towers(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.backbone == "clip":
            tokens = self.base_model.encode_image(images)
            return tokens[:, 0], tokens[:, 1:]
        return self.base_model.encode_image(images)

    def _text_towers(self, caption_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.backbone == "clip":
            tokens = self.base_model.encode_text(caption_ids)
            rows = torch.arange(tokens.shape[0], device=tokens.device)
            return tokens[rows, self.text_format.global_positions(caption_ids)], tokens
        return self.base_model.encode_text(caption_ids)

    # Chỉ dùng hook khi chọn một phần token của CLIP.
    def _keep_block_input(self, tower: str):
        def hook(_module, args):
            self._block_inputs[tower] = args[0]

        return hook

    def _last_attention(self, tower: str) -> torch.Tensor:
        """Last-layer attention [N, L, L] of the tower that just ran (consumes the stored block input)."""
        transformer = self.base_model.visual.transformer if tower == "visual" else self.base_model.transformer
        return last_block_attention(transformer.resblocks[-1], self._block_inputs.pop(tower))

    def image_local_mask(self, patches: torch.Tensor) -> torch.Tensor:
        """[B, P] bool. RDE TSE: patches ranked by the CLS row of the last-layer attention."""
        allowed = torch.ones(patches.shape[:2], dtype=torch.bool, device=patches.device)
        if self.la_select_ratio >= 1.0:
            return allowed
        scores = self._last_attention("visual")[:, 0, 1:]  # CLS row, patch columns
        return top_fraction_mask(scores, allowed, max(1, int(patches.shape[1] * self.la_select_ratio)))

    def text_local_mask(self, caption_ids: torch.Tensor) -> torch.Tensor:
        """[B, L] bool. RDE TSE: content tokens ranked by the EOT row of the last-layer attention."""
        allowed = self.text_format.content_mask(caption_ids)
        if self.la_select_ratio >= 1.0:
            return allowed
        attn = self._last_attention("text")
        rows = torch.arange(attn.shape[0], device=attn.device)
        scores = attn[rows, self.text_format.global_positions(caption_ids)]  # EOT row
        k = max(
            1, int((caption_ids.shape[1] - 2) * self.la_select_ratio)
        )  # RDE: (context - SOT - EOT) * ratio
        return top_fraction_mask(scores, allowed, k)

    def encode_image(self, images, return_tokens=False):
        global_feat, patches = self._image_towers(images)
        local_feat = None
        if self.use_la:
            local_feat = self.visual_la(patches, self.image_local_mask(patches))
        if return_tokens:
            return global_feat.float(), local_feat, patches
        return global_feat.float(), local_feat

    def encode_text(self, caption_ids, return_tokens=False):
        global_feat, tokens = self._text_towers(caption_ids)
        local_feat = None
        if self.use_la:
            local_feat = self.textual_la(tokens, self.text_local_mask(caption_ids))
        if return_tokens:
            return global_feat.float(), local_feat, tokens
        return global_feat.float(), local_feat

    def forward(self, images, caption_ids):
        # NTA dùng lại các token trước LA nên mỗi encoder chỉ chạy một lần.
        image, image_local, patches = self.encode_image(images, return_tokens=True)
        text, text_local, tokens = self.encode_text(caption_ids, return_tokens=True)
        return {
            "image_patches": patches,
            "text_tokens": tokens,
            "i_global": image,
            "t_global": text,
            "i_local": image_local,
            "t_local": text_local,
            "i_logits": self.classifier(image).float(),
            "t_logits": self.classifier(text).float(),
        }

    def token_embedding(self) -> nn.Parameter:
        if self.backbone == "clip":
            return self.base_model.token_embedding.weight
        return self.base_model.text_model.embeddings.token_embedding.weight


def build_model(cfg, num_classes: int) -> ViLNM:
    """Chọn backbone và tokenizer theo cấu hình."""
    m = cfg.model
    weights = cfg.runtime.weights_path
    cache = cfg.runtime.clip_cache
    if m.backbone == "siglip":
        from model.siglip import build_siglip

        base, fmt, encode = build_siglip(m.pretrain, weights, cache)
    else:
        base = build_clip(m.pretrain, cfg.data.img_size, m.stride_size, weights, cache)
        fmt, encode = clip_format(cfg.data.text_length), clip_encoder

    model = ViLNM(
        base,
        num_classes,
        use_la=m.use_la,
        la_hidden=m.la_hidden,
        la_dim=m.la_dim,
        init_seed=cfg.seed,
        backbone=m.backbone,
        text_format=fmt,
        la_select_ratio=m.la_select_ratio,
    )
    if m.freeze_token_embedding:
        model.token_embedding().requires_grad_(False)
    model.encode_caption = encode
    return model.float()
