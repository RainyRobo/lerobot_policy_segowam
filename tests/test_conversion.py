"""Lossless source-to-native tensor mapping and explicit local depth assets."""

import pytest
import torch

from lerobot_policy_segowam._model.models.geometry.depth_vae import read_depth_vae
from lerobot_policy_segowam._model.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from lerobot_policy_segowam.convert_checkpoint import native_key


def test_source_container_mapping():
    assert native_key("mot.mixtures.video.blocks.0.weight") == "model.video_expert.blocks.0.weight"
    assert native_key("mot.mixtures.action.head.bias") == "model.action_expert.head.bias"
    assert native_key("semantic_encoder.model.weight") == "model.semantic_encoder.model.weight"


def test_depth_asset_never_falls_back_to_download_or_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("DEPTH_DVAE_WEIGHTS", "/some/other/asset")
    with pytest.raises(FileNotFoundError):
        read_depth_vae(tmp_path / "missing.pt")
    source = tmp_path / "depth.pt"
    torch.save(
        {"latent_mean": torch.zeros(48), "latent_std": torch.ones(48), "model.weight": torch.ones(2)}, source
    )
    state, mean, std = read_depth_vae(source)
    assert torch.equal(state["weight"], torch.ones(2))
    assert mean.shape == std.shape == (48,)


def test_embedded_tokenizer_matches_original_backend():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "pick": 2, "cup": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    original = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
    restored = HuggingfaceTokenizer.from_config(
        {"backend": backend.to_str(), "special_tokens": original.special_tokens_map, "seq_len": 8}
    )
    ids, mask = restored(["pick cup"], return_mask=True)
    expected = original(
        ["pick cup"], padding="max_length", truncation=True, max_length=8, return_tensors="pt"
    )
    assert torch.equal(ids, expected.input_ids)
    assert torch.equal(mask, expected.attention_mask)
