# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the LeRobot boundary, separate from model benchmarks."""

from collections import deque

import pytest
import torch
from lerobot.policies.factory import get_policy_class
from lerobot.policies.pretrained import PreTrainedPolicy
from torch import nn

from lerobot_policy_segowam.configuration_segowam import CAMERAS, SeGoWAMConfig
from lerobot_policy_segowam.modeling_segowam import SeGoWAMPolicy, prepare_views
from lerobot_policy_segowam.processor_segowam import (
    checkpoint_statistics,
    make_segowam_pre_post_processors,
)


def observations(training=False):
    prefix = (2, 9) if training else (2,)
    batch = {"task": ["pick up the cup", "close the drawer"]}
    for camera in CAMERAS:
        batch[f"observation.images.{camera}"] = torch.rand(*prefix, 3, 24, 32)
        batch[f"observation.depth.{camera}"] = torch.full((*prefix, 1, 24, 32), 750.0)
        if training:
            for kind in ("images", "depth"):
                mask = torch.zeros(2, 9, dtype=torch.bool)
                mask[1, -2:] = True
                batch[f"observation.{kind}.{camera}_is_pad"] = mask
    batch["observation.state"] = torch.randn(2, 1, 14) if training else torch.randn(2, 14)
    return batch


def policy_shell():
    policy = SeGoWAMPolicy.__new__(SeGoWAMPolicy)
    PreTrainedPolicy.__init__(policy, SeGoWAMConfig(device="cpu", dtype=torch.float32, n_action_steps=2))
    policy.register_buffer("_tokenizer_backend", torch.zeros(0, dtype=torch.uint8))
    policy.reset()
    return policy


def test_registration_and_sampling():
    config = SeGoWAMConfig(device="cpu")
    assert get_policy_class("segowam") is SeGoWAMPolicy
    assert config.observation_delta_indices == list(range(0, 33, 4))
    assert config.state_observation_delta_indices == [0]
    assert config.action_delta_indices == list(range(32))
    with pytest.raises(ValueError, match="chunk_size"):
        SeGoWAMConfig(device="cpu", chunk_size=16)


def test_depth_units_and_rgb_resizing():
    batch = observations()
    views, depth = prepare_views(batch, training=False)
    assert views["high"].shape == (2, 1, 3, 256, 320)
    assert views["left"].shape == (2, 1, 3, 128, 160)
    assert depth.shape == (2, 1, 1, 384, 320)
    torch.testing.assert_close(depth, torch.zeros_like(depth), atol=1e-7, rtol=0)
    metres = dict(batch)
    for camera in CAMERAS:
        metres[f"observation.depth.{camera}"] = batch[f"observation.depth.{camera}"] / 1000
    _, alternate = prepare_views(metres, training=False, depth_unit="m")
    assert torch.equal(depth, alternate)
    batch["observation.images.head_camera"] *= 255
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        prepare_views(batch, training=False)


def test_original_normalization_including_epsilon_and_processor_reload(tmp_path):
    # Zero variance exposes the difference between the source inverse and the default LeRobot inverse.
    mean, std = torch.arange(14).float(), torch.zeros(14)
    raw = {
        field: {"default": {"global_mean": mean.tolist(), "global_std": std.tolist()}}
        for field in ("state", "action")
    }
    config = SeGoWAMConfig(device="cpu")
    pre, post = make_segowam_pre_post_processors(config, checkpoint_statistics(raw))
    batch = {"observation.state": mean[None] + 1, "action": mean[None, None] + 1}
    normalized = pre(batch)
    assert torch.equal(normalized["observation.state"], torch.full((1, 14), 1e8))
    actions = torch.ones(2, 32, 14)
    expected = actions * (std + 1e-8) + mean
    assert torch.equal(post(actions), expected)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    from lerobot.policies.factory import make_pre_post_processors

    restored_pre, restored_post = make_pre_post_processors(config, pretrained_path=tmp_path)
    assert torch.equal(restored_pre(batch)["observation.state"], normalized["observation.state"])
    assert torch.equal(restored_post(actions), expected)
    # Match lerobot-train's fresh fine-tuning overrides: its dataset may have
    # different moments, but released model coordinates must remain unchanged.
    overrides = {
        "normalizer_processor": {"stats": {"observation.state": {"mean": mean, "std": torch.ones(14)}}}
    }
    training_pre, training_post = make_pre_post_processors(
        config,
        pretrained_path=tmp_path,
        preprocessor_overrides=overrides,
        postprocessor_overrides={
            "unnormalizer_processor": {"stats": {"action": {"mean": mean, "std": torch.ones(14)}}}
        },
    )
    assert "stats" in overrides["normalizer_processor"]
    assert torch.equal(training_pre(batch)["observation.state"], normalized["observation.state"])
    assert torch.equal(training_post(actions), expected)


def test_action_queue_replans_and_reset_discards_previous_episode(monkeypatch):
    policy = policy_shell()
    calls = []

    def predict(batch, **kwargs):
        calls.append(batch)
        return torch.arange(32).float()[None, :, None].expand(2, 32, 14) + 100 * len(calls)

    monkeypatch.setattr(policy, "predict_action_chunk", predict)
    assert policy.select_action({})[0, 0].item() == 100
    assert policy.select_action({})[0, 0].item() == 101
    assert policy.select_action({})[0, 0].item() == 200
    policy.reset()
    assert isinstance(policy._action_queue, deque)
    assert policy.select_action({})[0, 0].item() == 300
    policy.drop_queued_actions()
    assert not policy._action_queue


def test_training_bridge_preserves_targets_masks_and_backpropagation():
    class LossProbe(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def encode_prompt(self, prompts):
            return torch.zeros(len(prompts), 3, 8), torch.ones(len(prompts), 3, dtype=torch.bool)

        def forward(self, sample):
            self.sample = sample
            return self.weight * sample["action"].square().mean(), {}

    policy = policy_shell()
    policy.model = LossProbe()
    batch = observations(training=True)
    batch["action"] = torch.randn(2, 32, 14)
    batch["action_is_pad"] = torch.zeros(2, 32, dtype=torch.bool)
    batch["action_is_pad"][1, -8:] = True
    loss, _ = policy(batch)
    loss.backward()
    sample = policy.model.sample
    assert torch.isfinite(policy.model.weight.grad)
    assert sample["video"].shape == (2, 3, 9, 384, 320)
    assert torch.equal(sample["action"], batch["action"])
    assert torch.equal(sample["image_is_pad"], batch["observation.images.head_camera_is_pad"])
    assert torch.equal(sample["action_is_pad"], batch["action_is_pad"])
    assert torch.equal(sample["depth_condition_frame"], sample["depth_vae_frame"][:, :, :1])
    assert sample["proprio"].shape == (2, 1, 14)


def tiny_policy():
    from tests.test_model import tiny_model

    class SemanticEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Conv2d(3, 8, 1)

        def encode_views_and_tile(self, views):
            frames = views["high"]
            features = self.model(nn.functional.adaptive_avg_pool2d(frames.flatten(0, 1), (3, 2)))
            return features.unflatten(0, frames.shape[:2]).permute(0, 2, 1, 3, 4)

    policy = policy_shell()
    policy.model = tiny_model(action_dim=14)
    policy.model.semantic_encoder = SemanticEncoder()
    policy.model.encode_prompt = lambda prompts: (
        torch.zeros(len(prompts), 3, 8),
        torch.ones(len(prompts), 3, dtype=torch.bool),
    )
    return policy


def test_policy_backpropagates_all_four_real_tiny_model_losses():
    policy = tiny_policy()
    policy.train()
    batch = observations(training=True)
    batch["action"] = torch.randn(2, 32, 14)
    batch["action_is_pad"] = torch.zeros(2, 32, dtype=torch.bool)
    loss, metrics = policy(batch)
    assert torch.isfinite(loss)
    assert {"loss_action", "loss_video", "loss_depth", "loss_semantic"} <= metrics.keys()
    loss.backward()
    assert torch.isfinite(policy.model.proprio_encoder.weight.grad).all()
    assert any(parameter.grad is not None for parameter in policy.model.action_expert.parameters())
    assert any(parameter.grad is not None for parameter in policy.model.video_expert.parameters())
    assert all(parameter.grad is None for parameter in policy.model.semantic_encoder.parameters())
    step = policy.model.video_expert.moe_router.aux_step.clone()
    before = policy.model.proprio_encoder.weight.detach().clone()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-4)
    optimizer.step()
    policy.update()
    assert not torch.equal(before, policy.model.proprio_encoder.weight)
    assert policy.model.video_expert.moe_router.aux_step.item() == step.item() + 1
    policy.to(dtype=torch.float64)
    assert next(policy.model.semantic_encoder.parameters()).dtype == torch.float64
    assert policy.model.depth_vae.mean.dtype == torch.float64
    assert policy.model.torch_dtype == torch.float64


@pytest.mark.dataset
def test_native_trainer_accumulation_updates_router_once():
    pytest.importorskip("datasets")
    from accelerate import Accelerator
    from lerobot.scripts.lerobot_train import update_policy
    from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    policy = tiny_policy()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-4)
    policy, optimizer = accelerator.prepare(policy, optimizer)
    model = accelerator.unwrap_model(policy).model
    batch = observations(training=True)
    batch["action"] = torch.randn(2, 32, 14)
    batch["action_is_pad"] = torch.zeros(2, 32, dtype=torch.bool)
    tracker = MetricsTracker(
        2,
        64,
        2,
        {name: AverageMeter(name, ":.3f") for name in ("loss", "grad_norm", "lr", "update_s", "gpu_mem_gb")},
    )
    step = model.video_expert.moe_router.aux_step.item()
    before = model.proprio_encoder.weight.detach().clone()
    for microbatch in range(2):
        _, metrics = update_policy(tracker, policy, batch, optimizer, 1.0, accelerator)
        assert {"loss_action", "loss_video", "loss_depth", "loss_semantic"} <= metrics.keys()
        assert model.video_expert.moe_router.aux_step.item() == step + microbatch
        assert torch.equal(before, model.proprio_encoder.weight) == (microbatch == 0)
    accelerator.free_memory()
