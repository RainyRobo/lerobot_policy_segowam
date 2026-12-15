# SPDX-License-Identifier: Apache-2.0
"""Local EnvHub entry point for RoboTwin RGB-D evaluation."""

from lerobot_policy_segowam.robotwin_env import LEROBOT_SIM, make_env

__all__ = ["LEROBOT_SIM", "make_env"]
