"""Exercise package-prefix discovery and the native serialization contract."""

import subprocess
import sys

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy

from lerobot_policy_segowam import SeGoWAMPolicy
from tests.test_policy import tiny_policy


def test_automatic_discovery_in_fresh_process():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from lerobot.utils.import_utils import register_third_party_plugins; "
            "from lerobot.configs import PreTrainedConfig; "
            "register_third_party_plugins(); "
            "assert PreTrainedConfig.get_choice_class('segowam').__module__.startswith('lerobot_policy_segowam')",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0


def test_save_and_load_methods_are_inherited():
    for method in ("from_pretrained", "_save_pretrained", "_load_checkpoint", "_load_as_safetensor"):
        assert method not in SeGoWAMPolicy.__dict__
    assert SeGoWAMPolicy.from_pretrained.__func__ is PreTrainedPolicy.from_pretrained.__func__


def test_standard_roundtrip_restores_frozen_encoders_and_training_counter(tmp_path, monkeypatch):
    from lerobot_policy_segowam._model.models.wan22 import wam

    policy = tiny_policy().train()
    initial_step = policy.model.video_expert.moe_router.aux_step.item()
    for _ in range(3):
        policy.update()
    policy.save_pretrained(tmp_path)
    monkeypatch.setattr(wam, "create_from_config", lambda *args, **kwargs: tiny_policy().model)
    restored = SeGoWAMPolicy.from_pretrained(tmp_path, strict=True)
    assert isinstance(restored.config, PreTrainedConfig)
    assert not restored.training
    assert restored.model.video_expert.moe_router.aux_step.item() == initial_step + 3
    assert set(restored.state_dict()) == set(policy.state_dict())
    assert any(key.startswith("model.semantic_encoder.") for key in policy.state_dict())
    assert any(key.startswith("model.depth_vae.") for key in policy.state_dict())
    for key, tensor in policy.state_dict().items():
        torch.testing.assert_close(tensor, restored.state_dict()[key], atol=0, rtol=0)
