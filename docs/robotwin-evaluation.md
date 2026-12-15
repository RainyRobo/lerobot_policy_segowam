# RoboTwin evaluation

`examples/robotwin_env.py` exposes RoboTwin to `lerobot-eval` through EnvHub. It
replays the fixed scene seeds, instructions and scene settings of the
[SeGo-WAM evaluation protocol](https://github.com/RainyRobo/SeGo-WAM/blob/5a9e291d72f0db7573ecadd7d8901cc71957e5fc/docs/evaluation.md),
so results are directly comparable with the paper.

## Setup

Check out SeGo-WAM at `5a9e291d72f0db7573ecadd7d8901cc71957e5fc` with RoboTwin at
`bf44be51cf5717a5595ce59447f2cf5263d2aa95`, and download the RoboTwin assets as
described in its setup guide.

The simulator needs NumPy 1 (MPLib 0.2.1) while LeRobot 0.7.0 needs NumPy 2, so
install the simulator stack into a separate directory placed first on
`PYTHONPATH`. Build cuRobo against the same Python and PyTorch as `lerobot-eval`.

```bash
uv pip install -e '.[data]'
export ROBOTWIN_DEPS="$VIRTUAL_ENV/robotwin-deps"
uv pip install --target "$ROBOTWIN_DEPS" \
  'sapien==3.0.0b1' 'mplib==0.2.1' 'numpy==1.26.4' 'pyarrow==22.0.0' 'pandas==2.3.3' \
  'open3d==0.19.0' 'scipy==1.15.3' 'toppra==0.6.3' \
  'warp-lang==1.2.1' 'transforms3d==0.4.2' 'trimesh==4.4.3' \
  numpy-quaternion yourdfpy 'pyglet<2' importlib-resources \
  matplotlib scikit-image 'setuptools<81'
uv pip install setuptools-scm wheel ninja pybind11 msgpack 'websockets>=14'
CUDA_HOME=/usr/local/cuda-12.8 uv pip install --no-build-isolation --no-deps \
  'git+https://github.com/NVlabs/curobo.git@0a50de1ba72db304195d59d9d0b1ed269696047f'
export PYTHONPATH="$ROBOTWIN_DEPS${PYTHONPATH:+:$PYTHONPATH}"
```

Set the paths from the plugin checkout:

```bash
export SEGOWAM_PLUGIN_ROOT="$PWD"
export SEGOWAM_SOURCE_ROOT=/absolute/path/to/SeGo-WAM
export ROBOTWIN_ROOT="$SEGOWAM_SOURCE_ROOT/third_party/RoboTwin"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python "$SEGOWAM_SOURCE_ROOT/scripts/patch_robotwin_dependencies.py"
```

On headless NVIDIA machines, point Vulkan and EGL at the SAPIEN libraries:

```bash
export VK_ICD_FILENAMES="$ROBOTWIN_DEPS/sapien/vulkan_library/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$ROBOTWIN_DEPS/sapien/vulkan_library/10_nvidia.json"
```

## Run

`robotwin_eval MODEL REVISION PHASE TASK START EPISODES` evaluates one checkpoint
on episodes `START` to `START+EPISODES-1` of one task. `PHASE` is `clean` or
`random`. Run it from the RoboTwin checkout, which resolves assets relative to
the working directory.

```bash
robotwin_eval() (
  cd "$ROBOTWIN_ROOT"
  lerobot-eval \
    --policy.path="RainyBot/SeGo-WAM-LeRobot-RoboTwin-$1" \
    --policy.pretrained_revision="$2" \
    --policy.device=cuda \
    --env.type=envhub \
    --env.hub_path="$SEGOWAM_PLUGIN_ROOT/examples:robotwin_env.py" \
    --env.trust_remote_code=true \
    --env.max_parallel_tasks=1 \
    --env.make_env_kwargs="{\"tasks\":[\"$4\"],\"phase\":\"$3\"}" \
    --seed="$5" --eval.n_episodes="$6" --eval.batch_size=2 --eval.use_async_envs=true \
    --output_dir="$SEGOWAM_PLUGIN_ROOT/outputs/robotwin/$1/$3/$4/$5_$6"
)

robotwin_eval Clean2Random a162f63211879c389cc191a1297fb33be5fd068d clean click_bell 0 20
robotwin_eval Full 4dfe5f208706c3a3fd5841127ef266541e59257a random adjust_bottle 0 20
```

`--seed` is the index of the first episode in the task's fixed list of 100, not
a random seed. Each run writes `eval_info.json` to its output directory, and the
log records the scene seed of every episode.

## Full protocol

The full protocol is 50 tasks × 2 scenes × 100 episodes per checkpoint. Split it
into independent runs (for example start indices 0, 20, 40, 60 and 80 with 20
episodes each) and distribute them across GPUs with `CUDA_VISIBLE_DEVICES`.
Keep the episode count divisible by `--eval.batch_size`, keep `START + EPISODES`
at most 100, and keep `--env.max_parallel_tasks=1`: the policy holds one action
queue per rollout batch.

Success rates are reported in the [paper](https://arxiv.org/abs/2611.35609).
