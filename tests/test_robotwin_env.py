import hashlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from lerobot.envs.configs import HubEnvConfig
from lerobot.envs.utils import validate_checkpoint

from lerobot_policy_segowam import SeGoWAMConfig, robotwin_env
from lerobot_policy_segowam.robotwin_env import CAMERAS, HEIGHT, WIDTH, RoboTwinRGBD


def test_envhub_robotwin_matches_checkpoint_features(tmp_path, monkeypatch):
    (tmp_path / "task_config").mkdir()
    (tmp_path / "task_config/_eval_step_limit.yml").write_text("click_bell: 400\n")
    monkeypatch.setenv("SEGOWAM_SOURCE_ROOT", str(tmp_path))
    monkeypatch.setenv("ROBOTWIN_ROOT", str(tmp_path))
    examples = Path(__file__).resolve().parents[1] / "examples"
    cfg = HubEnvConfig(
        hub_path=f"{examples}:robotwin_env.py",
        trust_remote_code=True,
        make_env_kwargs={"tasks": ["click_bell"]},
    )
    env = cfg.create_env()
    try:
        validate_checkpoint(env.descriptor, SeGoWAMConfig(device="cpu"), {})
        assert env.call("_max_episode_steps") == (400,)
    finally:
        env.close()


def test_robotwin_observation_keeps_depth_units_and_view_order(tmp_path):
    (tmp_path / "task_config").mkdir()
    (tmp_path / "task_config/_eval_step_limit.yml").write_text("click_bell: 400\n")
    env = RoboTwinRGBD("click_bell", "clean", tmp_path, tmp_path)
    state = np.arange(14, dtype=np.float64)
    raw = {
        "observation": {
            camera: {
                "rgb": np.full((HEIGHT, WIDTH, 3), index, dtype=np.uint8),
                "depth": np.full((HEIGHT, WIDTH), 1000 + index, dtype=np.float64),
            }
            for index, camera in enumerate(CAMERAS)
        },
        "joint_action": {"vector": state},
    }
    env._env = SimpleNamespace(get_obs=lambda: raw)
    observation = env._read_observation()
    for index, camera in enumerate(CAMERAS):
        rgb = observation["pixels"][camera]
        depth = observation[f"depth.{camera}"]
        assert rgb.shape == (HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8
        assert depth.shape == (1, HEIGHT, WIDTH) and depth.dtype == np.float32
        assert np.all(rgb == index)
        assert np.all(depth == 1000 + index)
    np.testing.assert_array_equal(observation["agent_pos"], state.astype(np.float32))


def test_robotwin_reset_uses_fixed_scene_seed(tmp_path, monkeypatch, capsys):
    (tmp_path / "task_config").mkdir()
    (tmp_path / "task_config/_eval_step_limit.yml").write_text("click_bell: 400\n")
    manifest = tmp_path / "click_bell/demo_randomized_seed42_n100.json"
    manifest.parent.mkdir()
    manifest.write_text("fixed manifest")
    entries = [{"seed": 4300000, "info": {}}, {"seed": 4300007, "info": {"arm": "right"}}]
    protocol = SimpleNamespace(
        BUNDLE=tmp_path,
        PHASES={"random": "demo_randomized"},
        read_episodes=Mock(return_value=entries),
        RngDomain=Mock(return_value=SimpleNamespace(activate=nullcontext)),
        choose_instruction=Mock(return_value="Press the bell."),
        initialize_task_state=Mock(),
        pin_clutter_bounds=Mock(),
    )
    simulator = SimpleNamespace(prepare_environment=Mock(return_value=(Mock(), {"clear_cache_freq": 10})))
    simulator.prepare_environment.return_value[0].setup_demo.side_effect = lambda **kwargs: (
        torch.ones(1, requires_grad=True).square().backward()
    )
    generator = Mock()
    monkeypatch.setitem(sys.modules, "experiments.robotwin.eval.protocol", protocol)
    monkeypatch.setitem(sys.modules, "experiments.robotwin.eval.manifest_simulator", simulator)
    monkeypatch.setitem(
        sys.modules, "generate_episode_instructions", SimpleNamespace(generate_episode_descriptions=generator)
    )
    monkeypatch.setattr(robotwin_env, "bootstrap", Mock())
    env = RoboTwinRGBD("click_bell", "random", tmp_path, tmp_path)
    monkeypatch.setattr(env, "_read_observation", Mock(return_value={}))
    robotwin_env.fixed_episodes.cache_clear()
    try:
        with torch.no_grad():
            env.reset(seed=1)
        protocol.read_episodes.assert_called_once_with("click_bell", "random")
        protocol.choose_instruction.assert_called_once_with(
            generator, "click_bell", 4300007, {"arm": "right"}
        )
        protocol.RngDomain.assert_called_once_with(4300007)
        protocol.pin_clutter_bounds.assert_called_once_with("click_bell", "random", 1)
        env._env.setup_demo.assert_called_once_with(
            now_ep_num=1, seed=4300007, is_test=True, clear_cache_freq=10
        )
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        assert f"episode_index=1 scene_seed=4300007 manifest_sha256={digest}" in capsys.readouterr().out
    finally:
        env.close()
        robotwin_env.fixed_episodes.cache_clear()
