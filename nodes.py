"""Node definitions (schema and wiring only; algorithms live in the domain modules)."""

import torch
from typing_extensions import override

import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .body_tokens import extract, intrinsics, person_boxes
from .motion_network import FRAME_RATE, load_body_motion
from .motion_sampling import sample

MODEL_FOLDER = "motion_capture"

# Payload contracts (plain dicts of CPU float32 tensors):
#   SAM3D_BODY_TOKENS: tokens (T, token_width); frame_start (int); boxes (T, 4) xyxy person boxes;
#     intrinsics (3, 3) used for every frame; image_size (H, W).
#   CAMERA_TRACK: rotation (T, 3, 3) and translation (T, 3), world-to-camera with OpenCV
#     camera axes; intrinsics (T, 3, 3) in source-frame pixels, or None.
#   BODY_MOTION: rotations (T, 52, 3, 3) local joint rotations; joint_positions (T, 52, 3)
#     world; root_path (T, 3) ground-plane root with height; shape (16,); foot_contacts (T, 4);
#     fps (float); frame_start (int). World is y-up, metres.
BodyMotionModel = io.Custom("BODY_MOTION_MODEL")
BodyTokens = io.Custom("SAM3D_BODY_TOKENS")
CameraTrack = io.Custom("CAMERA_TRACK")
BodyMotion = io.Custom("BODY_MOTION")
SAM3DBodyModel = io.Custom("SAM3D_BODY_MODEL")
SAM3TrackData = io.Custom("SAM3_TRACK_DATA")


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


class BodyMotion_ExtractTokens(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_ExtractTokens",
            display_name="Extract SAM3D Body Tokens",
            category="image/motion capture",
            description="Runs native SAM3D Body once over the clip for one person and keeps its body and hand "
                        "pose tokens, the conditioning the body motion model reads.",
            inputs=[
                SAM3DBodyModel.Input("sam3d_body_model"),
                io.Image.Input("image"),
                SAM3TrackData.Input("track_data", optional=True,
                                    tooltip="SAM3 Video Track output; takes precedence over bboxes."),
                io.BoundingBox.Input("bboxes", optional=True, force_input=True,
                                     tooltip="Per-frame detector boxes, used when no track is connected."),
                io.Int.Input("object_index", default=0, min=0, max=255,
                             tooltip="Which tracked object (or detection per frame) is the person."),
                io.Float.Input("fov", default=0.0, min=0.0, max=180.0, step=0.1, advanced=True,
                               tooltip="Vertical FOV in degrees. 0 = diagonal-focal default, as in SAM3D Predict."),
                io.Int.Input("batch_size", default=64, min=1, max=512, advanced=True,
                             tooltip="Frames per SAM3D pass. Larger uses more VRAM."),
            ],
            outputs=[BodyTokens.Output(display_name="tokens")],
        )

    @classmethod
    def execute(cls, sam3d_body_model, image, object_index, fov, batch_size,
                track_data=None, bboxes=None) -> io.NodeOutput:
        frame_start, boxes = person_boxes(image, track_data, bboxes, object_index)
        tokens = extract(sam3d_body_model, image, frame_start, boxes, fov, batch_size)
        height, width = int(image.shape[1]), int(image.shape[2])
        return io.NodeOutput({
            "tokens": tokens,
            "frame_start": frame_start,
            "boxes": boxes,
            "intrinsics": intrinsics(height, width, fov),
            "image_size": (height, width),
        })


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
        return [BodyMotion_Loader, BodyMotion_ExtractTokens, BodyMotion_Sample]


async def comfy_entrypoint() -> BodyMotionExtension:
    return BodyMotionExtension()
