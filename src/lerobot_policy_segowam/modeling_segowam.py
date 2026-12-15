# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LeRobot interfaces around the original SeGo-WAM joint training and sampler."""

from collections import deque
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Self

import torch
from lerobot.optim.optimizers import OptimizerParams
from lerobot.policies.chunk import ChunkPolicySpec
from lerobot.policies.pretrained import PreTrainedPolicy
from torch import Tensor
from torchvision.transforms import functional as vision

from .configuration_segowam import CAMERAS, SeGoWAMConfig

VIEW_KEYS = ("high", "left", "right")
VIEW_SIZES = ((256, 320), (128, 160), (128, 160))


def prepare_views(
    batch: dict[str, Any], *, training: bool, depth_unit: str = "mm"
) -> tuple[dict[str, Tensor], Tensor]:
    """Preserve source RGB resizing and native metric-depth preprocessing."""
    from ._model.models.geometry.depth_vae import depth_vae_frame

    if depth_unit not in ("m", "mm"):
        raise ValueError("Depth unit must be m or mm")
    views, depth_views = {}, {}
    for camera, key, size in zip(CAMERAS, VIEW_KEYS, VIEW_SIZES, strict=True):
        rgb = batch[f"observation.images.{camera}"]
        depth = batch[f"observation.depth.{camera}"]
        expected_rank = 5 if training else 4
        if rgb.ndim != expected_rank or rgb.shape[-3] != 3:
            raise ValueError(f"{camera}: expected RGB [B,T,3,H,W] for training or [B,3,H,W] for inference")
        if not rgb.is_floating_point() or not torch.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 1).any():
            raise ValueError(f"{camera}: RGB must be floating point in [0,1]")
        if depth.shape != (*rgb.shape[:-3], 1, *rgb.shape[-2:]):
            raise ValueError(f"{camera}: metric depth must have one channel on the RGB pixel grid")
        if not training:
            # lerobot-eval moves observations to the policy device. The
            # published RoboTwin sampler resizes RGB and assembles depth on CPU.
            rgb, depth = rgb.cpu()[:, None], depth.cpu()[:, None]
        if training and rgb.shape[1] != 9:
            raise ValueError("Training requires nine frames at offsets 0,4,...,32")
        shape = rgb.shape[:2]
        images = vision.resize(rgb.flatten(0, 1).float(), [240, 320], antialias=True)
        if training:
            images = images.clamp(0, 1)
        images = vision.resize(images, list(size), antialias=True)
        views[key] = (images.clamp(0, 1) if training else images).unflatten(0, shape)
        depth_views[key] = depth[:, :, 0].float() / (1000 if depth_unit == "mm" else 1)
    # The source depth function takes [T,H,W] for each view; preserve that per sample.
    depth_frames = torch.stack(
        [depth_vae_frame({key: value[i] for key, value in depth_views.items()}) for i in range(shape[0])]
    )
    return views, depth_frames


def first_frame_only(latent: Tensor) -> Tensor:
    """Keep the current-frame latent and zero the two future latent frames."""
    return torch.cat((latent[:, :, :1], latent.new_zeros(*latent.shape[:2], 2, *latent.shape[-2:])), dim=2)


class SeGoWAMPolicy(PreTrainedPolicy):
    """Fine-tune released RoboTwin weights and predict normalized action chunks."""

    config_class = SeGoWAMConfig
    name = "segowam"

    def __init__(self, config: SeGoWAMConfig, **kwargs: Any) -> None:
        super().__init__(config)
        config.validate_features()
        from ._model.models.wan22.wam import create_from_config

        self.config: SeGoWAMConfig = config
        # Standard LeRobot loading fills the ordinary state_dict after construction.
        self.model = create_from_config(config.model_config, device="cpu", dtype=config.dtype)
        self.register_buffer("_tokenizer_backend", torch.zeros(config.tokenizer_size, dtype=torch.uint8))
        self.model._semantic_compressor_ready = True
        self.model.train(False)
        self.model.conditioning_latent_noise = deepcopy(config.conditioning_latent_noise)
        self.model.video_expert.use_gradient_checkpointing = config.use_gradient_checkpointing
        self.model.action_expert.use_gradient_checkpointing = config.use_gradient_checkpointing
        moe = self.model.video_expert.moe_cfg
        if moe is not None:
            moe["aux_warmup_steps"] = config.moe_aux_warmup_steps
            if config.moe_aux_warmup_steps == 0:
                moe["aux_warmup_ratio"] = None
            self.model.video_expert.moe_router.aux_warmup_steps = config.moe_aux_warmup_steps
        self.reset()

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse=recurse)
        if hasattr(self, "model"):
            parameter = next(self.model.video_expert.parameters())
            self.model.device, self.model.torch_dtype = parameter.device, parameter.dtype
            semantic = self.model.semantic_encoder
            if semantic is not None:
                semantic._device, semantic._dtype = parameter.device, parameter.dtype
        return self

    def get_optim_params(self) -> OptimizerParams:
        return (parameter for parameter in self.model.parameters() if parameter.requires_grad)

    @torch.no_grad()
    def update(self) -> None:
        """Advance MoE warmup only after the trainer successfully updates parameters."""
        if self.model.video_expert.moe_cfg is not None:
            self.model.video_expert.moe_router.aux_step.add_(1)

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque()

    def chunk_inference_spec(self) -> ChunkPolicySpec:
        # Training samples future frames, which LeRobot's generic chunk runner does not provide.
        raise NotImplementedError(
            "SeGo-WAM supports select_action(); asynchronous inference and RTC are not supported"
        )

    def _prompts(self, batch: dict[str, Any], batch_size: int) -> list[str]:
        if getattr(self.model, "tokenizer", None) is None and self.config.tokenizer is not None:
            from ._model.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

            backend = self._tokenizer_backend.cpu().numpy().tobytes().decode("utf-8")
            self.model.tokenizer = HuggingfaceTokenizer.from_config(
                {**self.config.tokenizer, "backend": backend}
            )
        tasks = batch.get("task")
        if isinstance(tasks, str):
            tasks = [tasks] * batch_size
        if not isinstance(tasks, list | tuple) or len(tasks) != batch_size:
            raise ValueError("Provide one task string per batch element")
        return [self.config.prompt_template.format(task=task) for task in tasks]

    def forward(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, Any]]:
        """Compute the original four-stream joint loss from a LeRobot temporal batch."""
        views, depth = prepare_views(batch, training=True, depth_unit=self.config.depth_unit)
        action = batch["action"]
        if action.shape != (depth.shape[0], 32, 14):
            raise ValueError("Training actions must have shape [B,32,14]")
        masks = [batch[f"observation.images.{camera}_is_pad"] for camera in CAMERAS]
        masks += [batch[f"observation.depth.{camera}_is_pad"] for camera in CAMERAS]
        if any(mask.shape != (depth.shape[0], 9) for mask in masks):
            raise ValueError("Each RGB-D padding mask must have shape [B,9]")
        image_is_pad = torch.stack(masks).any(dim=0)
        mosaic = torch.cat((views["high"], torch.cat((views["left"], views["right"]), dim=-1)), dim=-2)
        with torch.no_grad():
            context, context_mask = self.model.encode_prompt(self._prompts(batch, depth.shape[0]))
        state = batch["observation.state"]
        if state.ndim == 2:
            state = state[:, None]
        if state.shape != (depth.shape[0], 1, 14) or not torch.isfinite(state).all():
            raise ValueError("Training requires one finite 14-component current state per sample")
        sample = {
            "video": mosaic.mul(2).sub(1).permute(0, 2, 1, 3, 4).contiguous(),
            "views": views,
            "depth_vae_frame": depth,
            "depth_condition_frame": depth[:, :, :1],
            "proprio": state,
            "action": action,
            "action_is_pad": batch["action_is_pad"],
            "image_is_pad": image_is_pad,
            "context": context,
            "context_mask": context_mask,
        }
        return self.model(sample)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Predict [B,32,14] actions from current RGB-D and normalized joint state."""
        from ._model.models.wan22.denoise_step_cache import DenoiseStepCache

        self.eval()
        views, depth = prepare_views(batch, training=False, depth_unit=self.config.depth_unit)
        state = batch["observation.state"]
        if state.shape != (depth.shape[0], 14) or not torch.isfinite(state).all():
            raise ValueError("Inference requires a finite state tensor [B,14]")
        prompts = self._prompts(batch, depth.shape[0])
        actions = []
        for i, prompt in enumerate(prompts):
            sample = {
                "views": {key: value[i : i + 1] for key, value in views.items()},
                "depth_condition_frame": depth[i : i + 1].to(self.model.device, self.model.torch_dtype),
            }
            semantic = self.model.encode_semantic_condition(sample)
            depth_condition = self.model.encode_depth_condition(sample)
            context, mask = self.model.encode_prompt(prompt)
            prediction = self.model.infer_joint_multimodal(
                depth_obs=first_frame_only(depth_condition),
                semantic_obs=first_frame_only(semantic),
                context=context,
                context_mask=mask,
                proprio=state[i],
                action_horizon=32,
                num_video_frames=9,
                num_inference_steps=self.config.num_inference_steps,
                sigma_shift=self.config.sigma_shift,
                seed=self.config.inference_seed,
                rand_device="cpu",
                return_world=False,
                skip_rgb_stream=True,
                cache_context=True,
                step_cache=DenoiseStepCache(**self.config.step_cache) if self.config.step_cache else None,
            )
            actions.append(prediction["action"].reshape(32, 14).float())
        return torch.stack(actions)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs: Any) -> Tensor:
        """Execute the configured prefix, then replan from a new current observation."""
        if not self._action_queue:
            chunk = self.predict_action_chunk(batch, **kwargs)
            self._action_queue.extend(chunk[:, : self.config.n_action_steps].transpose(0, 1))
        return self._action_queue.popleft()
