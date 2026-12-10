# RoboTwin RGB-D demonstrations

Install the `data` extra. To obtain the exact public simulator episode used for validation:

```bash
hf download JackLiu0406/RoboTwin2.0-Depth --repo-type dataset \
  --revision 40f9ed7639ddc66d762550a12994efadab8829e1 \
  --include 'click_bell/aloha-agilex_randomized_500/episode403.hdf5' --local-dir data/source
segowam-convert-dataset \
  --episodes data/source/click_bell/aloha-agilex_randomized_500/episode403.hdf5 \
  --output data/lerobot-rgbd --task 'Click the bell.' --fps 30
```

The converter takes native 240 × 320 RGB and uint16 depth in millimeters. Each
of `head_camera`, `left_camera` and `right_camera` supplies aligned
`observation.images.<camera>` and `observation.depth.<camera>` features.
At inference the policy takes float RGB in [0, 1]. For observations already in
meters, set the policy configuration's `depth_unit` to `"m"`.

Both `observation.state` and `action` use 14 absolute joint coordinates. Each
frame targets the next frame's joint position, so the 76-frame recording yields
75 samples. Supply the task and recording rate explicitly. The validation run
selected 30 FPS for this demonstration.

Training samples nine RGB-D frames at offsets 0, 4, …, 32, one current state
and 32 actions. Episode-aware masks identify padded samples. Both training
and inference use the released checkpoint's normalization moments.
