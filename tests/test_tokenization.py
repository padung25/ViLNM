import torch

from datasets.tokenization import (
    EOT_ID,
    MASK_ID,
    SOT_ID,
    build_caption_ids,
    content_mask,
    encode_content,
    encode_full,
    eot_positions,
    get_tokenizer,
    tokenize,
)

LONG_VI = (
    "người đàn ông tóc cắt ngắn, mặc áo phông màu xám nhạt có chữ màu đỏ trên ngực áo, quần màu xám nhạt, "
    "và đi đôi giày thể thao màu đen với dây giày màu đỏ."
)


def test_long_vietnamese_caption_keeps_75_content_tokens_and_eot():
    assert len(encode_full(LONG_VI)) > 75
    ids = tokenize(LONG_VI)
    assert ids[0].item() == SOT_ID and ids[-1].item() == EOT_ID
    assert torch.equal(ids[1:76], torch.tensor(encode_full(LONG_VI)[:75]))


def test_diacritics_roundtrip_through_bpe():
    content = encode_content("giày màu đỏ, áo xanh coban")
    assert get_tokenizer().decode(content).strip() == "giày màu đỏ , áo xanh coban"


def test_content_is_identified_by_position_not_by_nonzero_id():
    ids = build_caption_ids([0, 17, 0], text_length=8)  # id 0 is a valid BPE token
    assert ids.tolist() == [SOT_ID, 0, 17, 0, EOT_ID, 0, 0, 0]
    assert eot_positions(ids.unsqueeze(0)).item() == 4
    assert content_mask(ids.unsqueeze(0))[0].tolist() == [False, True, True, True, False, False, False, False]


def test_special_ids_survive_and_mask_is_below_eot():
    ids = build_caption_ids([MASK_ID, 5], text_length=6)
    assert ids.tolist() == [SOT_ID, MASK_ID, 5, EOT_ID, 0, 0]
    assert eot_positions(ids.unsqueeze(0)).item() == 3


def test_too_long_content_rejected():
    import pytest

    with pytest.raises(ValueError):
        build_caption_ids(list(range(80)), text_length=77)
