"""Convert explicitly supplied RoboTwin RGB-D HDF5 episodes to LeRobot v3."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .configuration_segowam import CAMERAS


def convert_dataset(episodes: list[Path], output: Path, *, repo_id: str, task: str, fps: int = 30) -> None:
    import h5py
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if output.exists():
        raise FileExistsError(output)
    features = {
        key: {"dtype": "float32", "shape": (14,), "names": None} for key in ("observation.state", "action")
    }
    for camera in CAMERAS:
        for kind, channels in (("images", 3), ("depth", 1)):
            features[f"observation.{kind}.{camera}"] = {
                "dtype": "image",
                "shape": (240, 320, channels),
                "names": ["height", "width", "channels"],
                **({"info": {"is_depth_map": True}} if kind == "depth" else {}),
            }
    writer = LeRobotDataset.create(repo_id, root=output, fps=fps, features=features, use_videos=False)
    for episode in episodes:
        with h5py.File(episode, "r") as source:
            state = np.asarray(source["joint_action/vector"], dtype=np.float32)
            if state.ndim != 2 or state.shape[1] != 14 or len(state) < 2 or not np.isfinite(state).all():
                raise ValueError(f"Invalid joint trajectory: {episode}")
            # Commands are next-step absolute joint targets; omit the last frame with no target.
            for index in range(len(state) - 1):
                frame = {"task": task, "observation.state": state[index], "action": state[index + 1]}
                for camera in CAMERAS:
                    for source_kind, target_kind in (("rgb", "images"), ("depth", "depth")):
                        item = source[f"observation/{camera}/{source_kind}"][index]
                        image = np.asarray(Image.open(io.BytesIO(item.tobytes())))
                        expected = (240, 320, 3) if source_kind == "rgb" else (240, 320)
                        if image.shape != expected or image.dtype != (
                            np.uint8 if source_kind == "rgb" else np.uint16
                        ):
                            raise ValueError(
                                f"Expected source {source_kind} {expected} with native uint8 RGB / uint16 mm depth"
                            )
                        frame[f"observation.{target_kind}.{camera}"] = (
                            image if source_kind == "rgb" else image[..., None]
                        )
                writer.add_frame(frame)
        writer.save_episode()
    writer.finalize()
    (output / "conversion.json").write_text(
        json.dumps(
            {
                "sources": [str(path.resolve()) for path in episodes],
                "task": task,
                "task_provenance": "explicit user-supplied instruction",
                "fps": fps,
                "action_semantics": "next-step absolute joint position, state[t+1]; final frame omitted",
                "depth_unit": "mm",
                "rgb_depth": "decoded without resampling",
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/segowam-rgbd")
    parser.add_argument("--task", required=True)
    parser.add_argument("--fps", type=int, required=True, help="Frame rate of the recorded source episode")
    args = parser.parse_args()
    convert_dataset(args.episodes, args.output, repo_id=args.repo_id, task=args.task, fps=args.fps)


if __name__ == "__main__":
    main()
