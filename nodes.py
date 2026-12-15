"""Node definitions (schema and wiring only; algorithms live in the domain modules)."""

import torch
from typing_extensions import override

import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .motion_network import FRAME_RATE, load_body_motion
from .motion_sampling import sample

MODEL_FOLDER = "motion_capture"

# Payload contracts (plain dicts of CPU float32 tensors):
#   SAM3D_BODY_TOKENS: tokens (T, token_width), frame_start (int).
#   CAMERA_TRACK: rotation (T, 3, 3) and translation (T, 3), world-to-camera with OpenCV
#     camera axes; intrinsics (T, 3, 3) in source-frame pixels, or None.
#   BODY_MOTION: rotations (T, 52, 3, 3) local joint rotations; joint_positions (T, 52, 3)
#     world; root_path (T, 3) ground-plane root with height; shape (16,); foot_contacts (T, 4);
#     fps (float); frame_start (int). World is y-up, metres.
BodyMotionModel = io.Custom("BODY_MOTION_MODEL")
BodyTokens = io.Custom("SAM3D_BODY_TOKENS")
CameraTrack = io.Custom("CAMERA_TRACK")
BodyMotion = io.Custom("BODY_MOTION")


class BodyMotion_Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_Loader",
            display_name="Load Body Motion Model",
            category="model/loaders",
            description="Loads a body motion model from models/motion_capture (or a mapped extra path).",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list(MODEL_FOLDER),
                    tooltip="body_motion is the recommended model; body_motion_pretrain is the pretraining checkpoint.",
                ),
            ],
            outputs=[BodyMotionModel.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise(MODEL_FOLDER, model_name)
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        return io.NodeOutput(load_body_motion(sd))


class BodyMotion_Sample(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_Sample",
            display_name="Sample Body Motion",
            category="image/motion capture",
            description="Generates world-space body motion for one tracked person from SAM3D Body tokens "
                        f"and an optional camera track. Frames are treated as {FRAME_RATE} fps.",
            inputs=[
                BodyMotionModel.Input("model"),
                BodyTokens.Input("tokens"),
                CameraTrack.Input("camera_track", optional=True,
                                  tooltip="Camera rotation per frame. Leave unconnected for a static camera."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=20, min=1, max=200,
                             tooltip="Flow integration steps; the model was validated with 20."),
            ],
            outputs=[BodyMotion.Output(display_name="motion")],
        )

    @classmethod
    def execute(cls, model, tokens, seed, steps, camera_track=None) -> io.NodeOutput:
        body_tokens = tokens["tokens"]
        frames = body_tokens.shape[0]
        if camera_track is None:
            rotation = torch.eye(3).expand(frames, 3, 3)
        else:
            rotation = camera_track["rotation"]
            if rotation.shape[0] != frames:
                raise ValueError(f"camera_track has {rotation.shape[0]} frames but tokens have {frames}")
        motion = sample(model, body_tokens, rotation, seed, steps)
        motion["fps"] = float(FRAME_RATE)
        motion["frame_start"] = int(tokens["frame_start"])
        return io.NodeOutput(motion)


class BodyMotionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [BodyMotion_Loader, BodyMotion_Sample]


async def comfy_entrypoint() -> BodyMotionExtension:
    return BodyMotionExtension()
