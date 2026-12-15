# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expose the upstream fixed RoboTwin episodes to LeRobot's EnvHub evaluator."""

import hashlib
import os
import sys
from functools import cache, partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from gymnasium import spaces
from lerobot.sim.integrations.robotwin import conventions

LEROBOT_SIM = conventions({"action_mode": "joint"})
CAMERAS = ("head_camera", "left_camera", "right_camera")
HEIGHT, WIDTH = 240, 320


@cache
def bootstrap(source_root, robotwin_root):
    # Runs in each simulator worker, so CUDA and SAPIEN are initialized there.
    sys.path.insert(0, str(source_root))
    from experiments.robotwin.eval.manifest_simulator import bootstrap_runtime

    bootstrap_runtime(robotwin_root)


@cache
def fixed_episodes(task, phase):
    from experiments.robotwin.eval.protocol import BUNDLE, PHASES, read_episodes

    manifest = BUNDLE / task / f"{PHASES[phase]}_seed42_n100.json"
    episodes = read_episodes(task, phase)
    return episodes, hashlib.sha256(manifest.read_bytes()).hexdigest()


class RoboTwinRGBD(gym.Env):
    def __init__(self, task, phase, source_root, robotwin_root):
        self.task = task
        self.task_description = task
        self.phase = phase
        self.source_root = Path(source_root).resolve()
        self.robotwin_root = Path(robotwin_root).resolve()
        self._env = None
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {camera: spaces.Box(0, 255, (HEIGHT, WIDTH, 3), np.uint8) for camera in CAMERAS}
                ),
                **{
                    f"depth.{camera}": spaces.Box(0, np.inf, (1, HEIGHT, WIDTH), np.float32)
                    for camera in CAMERAS
                },
                "agent_pos": spaces.Box(-np.inf, np.inf, (14,), np.float32),
            }
        )
        self.action_space = spaces.Box(-np.inf, np.inf, (14,), np.float32)
        with (self.robotwin_root / "task_config/_eval_step_limit.yml").open() as file:
            self._max_episode_steps = yaml.safe_load(file).get(task, 1000)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None or not 0 <= seed < 100:
            raise ValueError("Use --seed as the first fixed episode index (0 through 99).")
        self.close()
        bootstrap(self.source_root, self.robotwin_root)
        from experiments.robotwin.eval.manifest_simulator import prepare_environment
        from experiments.robotwin.eval.protocol import (
            RngDomain,
            choose_instruction,
            initialize_task_state,
            pin_clutter_bounds,
        )
        from generate_episode_instructions import generate_episode_descriptions

        episodes, manifest_sha256 = fixed_episodes(self.task, self.phase)
        entry = episodes[seed]
        self.task_description = choose_instruction(
            generate_episode_descriptions, self.task, entry["seed"], entry["info"]
        )
        self._domain = RngDomain(entry["seed"])
        self._env, args = prepare_environment(self.robotwin_root, self.task, self.phase, self.robotwin_root)
        self._clear_cache = (seed + 1) % args["clear_cache_freq"] == 0
        # cuRobo differentiates the initial trajectory even during policy evaluation.
        with self._domain.activate(), torch.enable_grad():
            pin_clutter_bounds(self.task, self.phase, seed)
            self._env.setup_demo(now_ep_num=seed, seed=entry["seed"], is_test=True, **args)
            initialize_task_state(self.task, self._env)
            self._env.set_instruction(self.task_description)
            self._observation = self._read_observation()
        # LeRobot runs async simulator workers without the parent process's logging setup.
        print(
            f"RoboTwin task={self.task} phase={self.phase} episode_index={seed} "
            f"scene_seed={entry['seed']} manifest_sha256={manifest_sha256}",
            flush=True,
        )
        return self._observation, {"is_success": False}

    def _read_observation(self):
        raw = self._env.get_obs()
        cameras = raw["observation"]
        return {
            "pixels": {camera: np.asarray(cameras[camera]["rgb"], dtype=np.uint8) for camera in CAMERAS},
            **{
                f"depth.{camera}": np.asarray(cameras[camera]["depth"], dtype=np.float32)[None]
                for camera in CAMERAS
            },
            "agent_pos": np.asarray(raw["joint_action"]["vector"], dtype=np.float32),
        }

    def step(self, action):
        with self._domain.activate():
            self._env.take_action(action, action_type="qpos")
            success = bool(self._env.eval_success)
            steps = self._env.take_action_cnt
            truncated = steps >= self._env.step_lim and not success
            # The original protocol observes at chunk boundaries, or every
            # step when observing also advances the random lighting state.
            if not (success or truncated) and (steps % 32 == 0 or self._env.crazy_random_light):
                self._observation = self._read_observation()
        return self._observation, float(success), success, truncated, {"is_success": success}

    def close(self):
        if self._env is not None:
            env, self._env = self._env, None
            with self._domain.activate():
                env.close_env(clear_cache=self._clear_cache)


def make_env(n_envs, use_async_envs, *, tasks, phase="clean"):
    """LeRobot creates and schedules its own rollout workers from these factories."""
    source_root = os.environ["SEGOWAM_SOURCE_ROOT"]
    robotwin_root = os.environ["ROBOTWIN_ROOT"]
    if phase not in {"clean", "random"} or not isinstance(tasks, list) or not tasks:
        raise ValueError("Pass a nonempty tasks list and phase 'clean' or 'random'.")
    return {
        task: {
            0: gym.vector.SyncVectorEnv(
                [partial(RoboTwinRGBD, task, phase, source_root, robotwin_root) for _ in range(n_envs)]
            )
        }
        for task in tasks
    }
