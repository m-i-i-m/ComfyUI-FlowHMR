# Body Motion for ComfyUI

Video to world-space human motion with the released FlowHMR weights, built on ComfyUI's
native SAM3D Body, SAM3 and Depth Anything 3 nodes. No extra dependencies, no downloads.

The model generates SMPL-H motion (y-up, metres, 30 fps) in a gravity-level world. It is
plausible motion, not a matchmove: camera rotation conditions it, but the result is not
locked to the plate.

## Nodes

| Node | Purpose |
|---|---|
| Load Body Motion Model | Loads `body_motion` / `body_motion_pretrain` weights |
| Extract SAM3D Body Tokens | Per-frame SAM3D Body tokens for one tracked person |
| DA3 Geometry to Camera Track | Camera from Depth Anything 3 multiview (Small or Base) |
| Sample Body Motion | Generates the motion from tokens (and optional camera track) |
| Body Motion Exchange SMPL-H Pose Data | Motion as SMPL-H pose data |
| Body Motion Exchange Sam3d Body Pose Data | Motion mapped onto SAM3D Body's MHR rig |
| Load SMPL-H NPZ Motion | SMPL-H motion `.npz` (poses, trans, betas) as pose data |

Pose data from the exchange nodes feeds native **Create 3D Animation File** (GLB or BVH),
saved with native **Save 3D Model**. Connect the node's `fps` output to its `fps` input.
Its `camera_translation` option controls root motion: `absolute` for the world path,
`centered` to start at the origin, `off` to stay in place.

## Workflow

```
Load Video -> SAM3 track -> Extract SAM3D Body Tokens -> Sample Body Motion
           -> (optional) Run Depth Anything 3 -> DA3 Geometry to Camera Track -> camera_track
Sample Body Motion -> Body Motion Exchange ... Pose Data -> Create 3D Animation File -> Save 3D Model
```

Leave `camera_track` unconnected for a locked-off shot.

## Models

Map these keys in `extra_model_paths.yaml`, or place files under `models/`:

```
motion_capture: <path>   # body_motion*.safetensors
body_models: <path>      # smplh/SMPLH_NEUTRAL.npz (SMPL-H nodes only)
```

SAM3D Body and Depth Anything 3 use their native model folders.

SMPL-H model files are licensed by the Max Planck Institute for Intelligent Systems
(non-commercial research). Download them yourself from the MANO site ("Extended SMPL+H",
`.npz`); they are not distributed here. `.pkl` model files are not supported.

## Limits

- Video should be 30 fps; motion is generated at 30 fps.
- Depth Anything 3 multiview runs all frames at once and can run out of memory on long clips.
- Body Motion Exchange Sam3d Body Pose Data uses the average MHR body shape and has no camera,
  so Render 3D Body Pose does not accept it.
