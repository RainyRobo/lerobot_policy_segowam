# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the released three-camera RoboTwin SeGo-WAM model."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig

from .architecture_segowam import ROBOTWIN_MODEL_CONFIG

CAMERAS = ("head_camera", "left_camera", "right_camera")


@PreTrainedConfig.register_subclass("segowam")
@dataclass
class SeGoWAMConfig(PreTrainedConfig):
    """Keep the published architecture and sampling defaults in each checkpoint."""

    input_features: dict[str, PolicyFeature] = field(default_factory=dict)
    output_features: dict[str, PolicyFeature] = field(default_factory=dict)
    dtype: torch.dtype | None = torch.bfloat16
    chunk_size: int = 32
    n_action_steps: int = 32
    num_inference_steps: int = 10
    inference_seed: int = 42
    sigma_shift: float | None = None
    depth_unit: str = "mm"
    step_cache: dict[str, Any] | None = field(
        default_factory=lambda: {"cosine_threshold": 0.99, "max_skips": 3}
    )
    model_config: dict[str, Any] = field(default_factory=lambda: deepcopy(ROBOTWIN_MODEL_CONFIG))
    prompt_template: str = (
        "A video recorded from a robot's point of view executing the following instruction: {task}"
    )
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 0.01
    moe_aux_warmup_steps: int = 5000
    tokenizer: dict[str, Any] | None = None
    tokenizer_size: int = 0
    use_gradient_checkpointing: bool = True
    conditioning_latent_noise: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": True,
            "probability": 0.1,
            "alpha_max": 0.2,
            "semantic": True,
            "depth": True,
        }
    )
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "ENV": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_obs_steps != 1 or self.chunk_size != 32:
            raise ValueError("Released RoboTwin checkpoints require n_obs_steps=1 and chunk_size=32")
        if not 0 < self.n_action_steps <= self.chunk_size or self.num_inference_steps < 1:
            raise ValueError("Require 0 < n_action_steps <= 32 and positive num_inference_steps")
        if self.depth_unit not in ("m", "mm") or self.moe_aux_warmup_steps < 0:
            raise ValueError("depth_unit must be m or mm; MoE warmup must be nonnegative")
        self.input_features = self.input_features or {
            **{
                f"observation.images.{camera}": PolicyFeature(FeatureType.VISUAL, (3, 240, 320))
                for camera in CAMERAS
            },
            **{
                f"observation.depth.{camera}": PolicyFeature(FeatureType.ENV, (1, 240, 320))
                for camera in CAMERAS
            },
            "observation.state": PolicyFeature(FeatureType.STATE, (14,)),
        }
        self.output_features = self.output_features or {"action": PolicyFeature(FeatureType.ACTION, (14,))}
        self.validate_features()

    @property
    def observation_delta_indices(self) -> list[int]:
        # Current frame plus eight future frames, spanning the 32-step action horizon.
        return list(range(0, 33, 4))

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def state_observation_delta_indices(self) -> list[int]:
        return [0]

    @property
    def reward_delta_indices(self) -> None:
        return None

    def validate_features(self) -> None:
        if self.robot_state_feature is None or self.robot_state_feature.shape != (14,):
            raise ValueError("SeGo-WAM requires observation.state with shape (14,)")
        if self.action_feature is None or self.action_feature.shape != (14,):
            raise ValueError("SeGo-WAM requires action with shape (14,)")
        for camera in CAMERAS:
            rgb = self.input_features.get(f"observation.images.{camera}")
            depth = self.input_features.get(f"observation.depth.{camera}")
            if rgb is None or rgb.type != FeatureType.VISUAL or len(rgb.shape) != 3 or rgb.shape[0] != 3:
                raise ValueError(f"Missing RGB feature for {camera}: expected (3,H,W)")
            if depth is None or depth.type != FeatureType.ENV or depth.shape != (1, *rgb.shape[1:]):
                raise ValueError(f"Depth for {camera} must have shape (1,H,W) on the RGB pixel grid")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay, betas=(0.9, 0.95))

    def get_scheduler_preset(self) -> None:
        return None
