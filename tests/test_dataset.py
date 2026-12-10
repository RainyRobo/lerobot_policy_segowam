# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise temporal RGB-D sampling through the real LeRobotDataset reader."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

pytest.importorskip("datasets")
pytest.importorskip("av")

from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from lerobot_policy_segowam.configuration_segowam import CAMERAS, SeGoWAMConfig
from lerobot_policy_segowam.modeling_segowam import prepare_views

pytestmark = pytest.mark.dataset


def test_rgb_depth_action_sampling_stays_inside_episode(tmp_path):
    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": None},
        "action": {"dtype": "float32", "shape": (14,), "names": None},
    }
    for camera in CAMERAS:
        for kind, channels in (("images", 3), ("depth", 1)):
            features[f"observation.{kind}.{camera}"] = {
                "dtype": "image",
                "shape": (24, 32, channels),
                "names": ["height", "width", "channels"],
                **({"info": {"is_depth_map": True}} if kind == "depth" else {}),
            }
    root = tmp_path / "rgbd"
    writer = LeRobotDataset.create("test/segowam", fps=10, features=features, root=root, use_videos=False)
    for episode, length in enumerate((8, 4)):
        for index in range(length):
            frame = {"task": "pick up the cup"}
            value = episode * 100 + index
            for key, feature in features.items():
                if key.startswith("observation.images."):
                    frame[key] = np.full(feature["shape"], value, dtype=np.uint8)
                elif key.startswith("observation.depth."):
                    frame[key] = np.full(feature["shape"], 750, dtype=np.uint16)
                else:
                    frame[key] = np.full(feature["shape"], value, dtype=np.float32)
            writer.add_frame(frame)
        writer.save_episode()
    writer.finalize()
    config = SeGoWAMConfig(device="cpu")
    delta_timestamps = resolve_delta_timestamps(config, writer.meta)
    reader = LeRobotDataset("test/segowam", root=root, delta_timestamps=delta_timestamps)
    sample = reader[7]
    assert sample["action"].shape == (32, 14)
    assert sample["observation.state"].shape == (1, 14)
    assert sample["action_is_pad"].tolist() == [False] + [True] * 31
    assert torch.equal(sample["action"], torch.full((32, 14), 7.0))
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        assert sample[key].shape == (9, 3, 24, 32)
        assert sample[f"{key}_is_pad"].tolist() == [False] + [True] * 8
        torch.testing.assert_close(sample[key], torch.full_like(sample[key], 7 / 255))
        assert torch.equal(sample[f"observation.depth.{camera}"], torch.full((9, 1, 24, 32), 750.0))
    batch = next(iter(DataLoader([sample], batch_size=1)))
    _, depth = prepare_views(batch, training=True, depth_unit=config.depth_unit)
    assert depth.shape == (1, 1, 9, 384, 320)
    assert torch.equal(depth, torch.zeros_like(depth))


def test_hdf5_converter_preserves_rgb_depth_and_next_joint_target(tmp_path):
    import io

    import h5py
    from PIL import Image

    from lerobot_policy_segowam.convert_dataset import convert_dataset

    source = tmp_path / "episode.hdf5"
    state = np.arange(42, dtype=np.float32).reshape(3, 14)
    with h5py.File(source, "w") as handle:
        handle.create_dataset("joint_action/vector", data=state)
        for camera in CAMERAS:
            for kind, array in (
                ("rgb", np.full((240, 320, 3), 89, dtype=np.uint8)),
                ("depth", np.full((240, 320), 1234, dtype=np.uint16)),
            ):
                stream = io.BytesIO()
                Image.fromarray(array).save(stream, format="PNG")
                data = stream.getvalue()
                handle.create_dataset(
                    f"observation/{camera}/{kind}", data=np.asarray([data] * 3, dtype=f"S{len(data)}")
                )
    output = tmp_path / "converted"
    convert_dataset([source], output, repo_id="test/segowam", task="Click the bell.", fps=30)
    dataset = LeRobotDataset("test/segowam", root=output)
    assert len(dataset) == 2
    assert torch.equal(dataset[0]["observation.state"], torch.from_numpy(state[0]))
    assert torch.equal(dataset[0]["action"], torch.from_numpy(state[1]))
    assert dataset[0]["task"] == "Click the bell."
    for camera in CAMERAS:
        assert torch.equal(dataset[0][f"observation.depth.{camera}"], torch.full((1, 240, 320), 1234.0))
        torch.testing.assert_close(
            dataset[0][f"observation.images.{camera}"], torch.full((3, 240, 320), 89 / 255)
        )
