# FlowHMR for ComfyUI

Video to world-space human motion with the released FlowHMR weights, built on ComfyUI's
native SAM3D Body, SAM3 and Depth Anything 3 nodes. Experimental; builds on Kijai's native
SAM3D Body implementation and reuses its workflow.

The model generates SMPL-H motion (y-up, metres, 30 fps) in a gravity-level world. It is
plausible motion, not a matchmove: camera rotation conditions it, but the result is not
locked to the plate.

## No Autodownload: 
Fetch them yourself or have an agent set it up.

## Node Pack: Body Motion

| Node | Purpose |
|---|---|
| Load Body Motion Model | Loads `body_motion` / `body_motion_pretrain` weights |
| Extract SAM3D Body Tokens | Per-frame SAM3D Body tokens for one tracked person |
| DA3 Geometry to Camera Track | Camera from Depth Anything 3 multiview (Small or Base) |
| Save Camera Track | Camera track as `.npz` in the output folder |
| Sample Body Motion | Generates the motion from tokens (and optional camera track) |
| Body Motion Exchange SMPL-H Pose Data | Motion as SMPL-H pose data |
| Body Motion Exchange Sam3d Body Pose Data | Motion mapped onto SAM3D Body's MHR rig |
| Load SMPL-H NPZ Motion | SMPL-H motion `.npz` (poses, trans, betas) as pose data |

Pose data from the exchange nodes feeds native **Create 3D Animation File** (GLB or BVH),
saved with native **Save 3D Model**. Connect the exchange node's `fps` output to Create 3D
Animation File's `fps` input. Its `camera_translation` option controls root motion:
`absolute` for the world path, `centered` to start at the origin, `off` to stay in place.

Save Camera Track writes `rotation` (N, 3, 3) and `translation` (N, 3) world-to-camera with
OpenCV camera axes, `intrinsics` (N, 3, 3) in source pixels and `image_size` (height, width).
Translation is in Depth Anything 3's own non-metric units.

## Workflow

See `workflow/utility_flow_hmr_smplh_sam3d_body.json`.

## Models

Map these keys in `extra_model_paths.yaml`, or place files under `models/`:

```
motion_capture: <path>   # body_motion*.safetensors
body_models: <path>      # smplh/SMPLH_NEUTRAL.npz (SMPL-H nodes only)
```

SAM3D Body and Depth Anything 3 use their native model folders.

The `body_motion` weights are the FlowHMR weights, converted. They are not redistributed
here: download the checkpoints from
[fafsaf1/flowhmr-0.46B](https://huggingface.co/fafsaf1/flowhmr-0.46B) and convert them
with ComfyUI's embedded python into your `motion_capture` folder:

```
python -I tools/convert_weights.py flowhmr_latest/flowhmr_latest.ckpt <out_dir> --name body_motion
python -I tools/convert_weights.py flowhmr_base/flowhmr_base.ckpt <out_dir> --name body_motion_pretrain
```

Add `--dtype bf16` for half-size `_bf16` files.

SMPL-H model files are licensed by the Max Planck Institute for Intelligent Systems
(non-commercial research). Download them yourself from the MANO site ("Extended SMPL+H",
`.npz`); they are not distributed here. `.pkl` model files are not supported.

## Limits

- Video should be 30 fps; motion is generated at 30 fps.
- Depth Anything 3 multiview runs all frames at once and can run out of memory on long clips.
- Body Motion Exchange Sam3d Body Pose Data uses the average MHR body shape and has no camera,
  so Render 3D Body Pose does not accept it.

## License

This node pack is MIT licensed (see `LICENSE`). FlowHMR, SAM3D Body and SMPL-H are covered
by their own respective licenses.

## Credits

Motion model and weights: the FlowHMR authors
([fafsaf1/flowhmr-0.46B](https://huggingface.co/fafsaf1/flowhmr-0.46B)).
SAM3D Body native implementation: Kijai.
