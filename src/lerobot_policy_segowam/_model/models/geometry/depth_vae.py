"""Prism DVAE: scalar metric depth, 48 latent channels, native statistics."""

import math
from pathlib import Path
import torch
import torch.nn.functional as F

PREPROCESS = {
    "unit": "metres",
    "near_m": 0.0,
    "far_m": 1.5,
    "resize": "bilinear",
    "align_corners": False,
    "layout": "robotwin_t",
    "normalization": "linear_minus_one_one",
    "posterior": "mean",
}


def resolve_depth_vae_preprocess(vae_config=None, *, view_layout="robotwin_t"):
    explicit = dict((vae_config or {}).get("preprocess") or {})
    return depth_vae_preprocess(view_layout, far_m=explicit.get("far_m", 1.5))


def depth_vae_preprocess(view_layout="robotwin_t", *, far_m=1.5):
    from lerobot_policy_segowam._model.view_layout import get_view_layout

    if (
        isinstance(far_m, bool)
        or not isinstance(far_m, (int, float))
        or (not math.isfinite(far_m))
        or (far_m <= 0)
    ):
        raise ValueError("DVAE depth upper bound must be finite and positive")
    return {
        **PREPROCESS,
        "far_m": float(far_m),
        "layout": get_view_layout(view_layout).name,
    }


def depth_vae_frame(depth_by_view, *, view_layout="robotwin_t", preprocess=None, sanitize=True):
    """Native metres [T,H,W] -> [1,T,H_out,W_out] for the selected camera layout.

    Normalize/clamp BEFORE bilinear resizing; do not pass nearest-resized
    pointmaps or RGB through this function. Zero depth maps to -1.
    """
    from lerobot_policy_segowam._model.view_layout import get_view_layout

    layout = get_view_layout(view_layout)
    contract = resolve_depth_vae_preprocess(
        {"preprocess": preprocess} if preprocess is not None else {},
        view_layout=layout.name,
    )
    far_m = contract["far_m"]
    frames = {}
    sizes = layout.view_sizes
    if set(depth_by_view) != set(sizes):
        raise ValueError(f"DVAE requires native {layout.view_keys} metric depth")
    for key, size in sizes.items():
        value = depth_by_view[key].float()
        if value.ndim != 3 or value.shape[0] < 1:
            raise ValueError("DVAE metric views must be [T,H,W]")
        if sanitize:
            value = torch.nan_to_num(value, nan=far_m, posinf=far_m, neginf=0.0)
        value = value.clamp(0, far_m).div(far_m).mul(2).sub(1)
        frames[key] = F.interpolate(value[:, None], size=size, mode="bilinear", align_corners=False)
    mosaic = torch.cat((frames["high"], torch.cat((frames["left"], frames["right"]), dim=-1)), dim=-2)
    return mosaic.permute(1, 0, 2, 3).contiguous()


def read_depth_vae(path):
    """Read an explicitly supplied local Prism checkpoint during conversion."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model_state", state)
        state = {key.removeprefix("model."): value for key, value in state.items()}
    mean, std = (torch.as_tensor(state[k], dtype=torch.float32) for k in ("latent_mean", "latent_std"))
    if (
        mean.shape != (48,)
        or std.shape != (48,)
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Prism DVAE requires finite 48-channel statistics and positive std")
    return state, mean, std
