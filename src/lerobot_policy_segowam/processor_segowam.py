# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standard normalization pipelines using the original checkpoint's statistics."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import PolicyAction, RobotObservation
from lerobot.processor import (
    ObservationProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStepRegistry,
    load_pretrained_policy_processors,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

from .configuration_segowam import CAMERAS, SeGoWAMConfig

FeatureMap = dict[PipelineFeatureType, dict[str, PolicyFeature]]


@ProcessorStepRegistry.register(name="segowam_depth_batch")
@dataclass
class SeGoWAMDepthBatchStep(ObservationProcessorStep):
    """Add the batch dimension to depth keys not handled by the default RGB step."""

    def observation(self, observation: RobotObservation) -> RobotObservation:
        for camera in CAMERAS:
            key = f"observation.depth.{camera}"
            if key in observation and observation[key].ndim == 3:
                observation[key] = observation[key].unsqueeze(0)
        return observation

    def transform_features(self, features: FeatureMap) -> FeatureMap:
        return features


def checkpoint_statistics(statistics: dict[str, Any]) -> dict[str, dict[str, torch.Tensor]]:
    """Translate source global moments without fitting new dataset statistics."""
    result = {}
    for source, target in (("state", "observation.state"), ("action", "action")):
        entry = statistics[source]
        entry = entry.get("default", entry)
        moments = {}
        for name in ("mean", "std"):
            value = torch.tensor(entry.get(f"global_{name}", entry.get(name)), dtype=torch.float32)
            if value.shape != (14,) or not torch.isfinite(value).all():
                raise ValueError(f"{source}.{name} must contain 14 finite values")
            if name == "std" and (value < 0).any():
                raise ValueError(f"{source}.std must be nonnegative")
            moments[name] = value
        result[target] = moments
    return result


def make_segowam_pre_post_processors(
    config: SeGoWAMConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Normalize state/actions; preserve RGB [0,1] and the configured depth unit."""
    # Source inverse is x * (std + 1e-8) + mean. LeRobot's default inverse uses std alone.
    # Store that effective scale once, then disable the normalizer's additional epsilon.
    stats = None
    if dataset_stats is not None:
        stats = {key: dict(value) for key, value in dataset_stats.items()}
        for key in ("observation.state", "action"):
            stats[key]["std"] = torch.as_tensor(stats[key]["std"], dtype=torch.float32) + 1e-8
    steps = make_default_policy_processor_steps(config, stats)
    steps.normalize.eps = 0.0
    steps.unnormalize.eps = 0.0
    return make_policy_processor_pipelines(
        [
            steps.rename_observations,
            steps.add_batch_dim,
            SeGoWAMDepthBatchStep(),
            steps.to_device,
            steps.normalize,
        ],
        [steps.unnormalize, steps.to_cpu],
    )


def make_segowam_pre_post_processors_from_pretrained(
    config: SeGoWAMConfig,
    pretrained_path: str | Path,
    *,
    revision: str | None = None,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
    preprocessor_config_filename: str = f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
    postprocessor_config_filename: str = f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
    **_: Any,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Keep checkpoint normalization authoritative during fine-tuning and resume."""
    # The trainer normally replaces saved moments with dataset moments. Released
    # SeGo-WAM weights require their original coordinate system and effective std.
    pre_overrides = {key: dict(value) for key, value in (preprocessor_overrides or {}).items()}
    post_overrides = {key: dict(value) for key, value in (postprocessor_overrides or {}).items()}
    for overrides, name in (
        (pre_overrides, "normalizer_processor"),
        (post_overrides, "unnormalizer_processor"),
    ):
        if name in overrides:
            overrides[name].pop("stats", None)
    return load_pretrained_policy_processors(
        pretrained_path,
        revision=revision,
        preprocessor_overrides=pre_overrides,
        postprocessor_overrides=post_overrides,
        preprocessor_config_filename=preprocessor_config_filename,
        postprocessor_config_filename=postprocessor_config_filename,
        trust_remote_code=config.trust_remote_code,
    )
