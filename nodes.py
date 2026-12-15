"""Node definitions (schema and wiring only; algorithms live in the domain modules)."""

import logging

import torch
from typing_extensions import override

import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .body_tokens import extract, geometry_camera, intrinsics, person_boxes
from .mhr_fit import build_pose_data
from .motion_network import FRAME_RATE, load_body_motion
from .motion_sampling import sample

MODEL_FOLDER = "motion_capture"

# Payload contracts (plain dicts of CPU float32 tensors):
#   SAM3D_BODY_TOKENS: tokens (T, token_width); frame_start (int); boxes (T, 4) xyxy person boxes;
#     intrinsics (3, 3) used for every frame; image_size (H, W); frame_count (frames in the clip);
#     observations: SAM3D's own estimate per token frame (dicts of numpy arrays);
#     camera_rotation (T, 3, 3) world-to-camera from Depth Anything 3, or None for a static camera.
#   BODY_MOTION: rotations (T, 52, 3, 3) local joint rotations; joint_positions (T, 52, 3)
#     world; root_path (T, 3) ground-plane root with height; shape (16,); foot_contacts (T, 4);
#     fps (float); frame_start (int). World is y-up, metres.
BodyMotionModel = io.Custom("BODY_MOTION_MODEL")
BodyTokens = io.Custom("SAM3D_BODY_TOKENS")
BodyMotion = io.Custom("BODY_MOTION")
SAM3DBodyModel = io.Custom("SAM3D_BODY_MODEL")
SAM3TrackData = io.Custom("SAM3_TRACK_DATA")
MHRPoseData = io.Custom("MHR_POSE_DATA")
DA3Geometry = io.Custom("DA3_GEOMETRY")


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
                DA3Geometry.Input("da3_geometry", optional=True,
                                  tooltip="Run Depth Anything 3 output (multiview, cam_dec) for the same frames. "
                                          "Supplies the camera: lens for SAM3D and rotation per frame for the "
                                          "motion. Leave unconnected for a static camera."),
                io.Int.Input("object_index", default=0, min=0, max=255,
                             tooltip="Which tracked object (or detection per frame) is the person."),
                io.Float.Input("fov", default=0.0, min=0.0, max=180.0, step=0.1, advanced=True,
                               tooltip="Vertical FOV in degrees when no da3_geometry is connected. "
                                       "0 = diagonal-focal default, as in SAM3D Predict."),
                io.Int.Input("batch_size", default=64, min=1, max=512, advanced=True,
                             tooltip="Frames per SAM3D pass. Larger uses more VRAM."),
            ],
            outputs=[BodyTokens.Output(display_name="tokens")],
        )

    @classmethod
    def execute(cls, sam3d_body_model, image, object_index, fov, batch_size,
                track_data=None, bboxes=None, da3_geometry=None) -> io.NodeOutput:
        frame_start, boxes = person_boxes(image, track_data, bboxes, object_index)
        height, width = int(image.shape[1]), int(image.shape[2])
        rotation = None
        if da3_geometry is not None:
            rotation, k = geometry_camera(da3_geometry, frame_start, boxes.shape[0], height, width)
            cam_int = k[None]
        else:
            k = intrinsics(height, width, fov)
            cam_int = k[None] if fov > 0 else None
        tokens, observations = extract(sam3d_body_model, image, frame_start, boxes, cam_int, batch_size)
        return io.NodeOutput({
            "tokens": tokens,
            "frame_start": frame_start,
            "boxes": boxes,
            "intrinsics": k,
            "image_size": (height, width),
            "frame_count": int(image.shape[0]),
            "observations": observations,
            "camera_rotation": rotation,
        })


class BodyMotion_Sample(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_Sample",
            display_name="Sample Body Motion",
            category="image/motion capture",
            description="Generates world-space body motion for one tracked person from SAM3D Body tokens "
                        f"Camera motion comes with the tokens. Frames are treated as {FRAME_RATE} fps.",
            inputs=[
                BodyMotionModel.Input("model"),
                BodyTokens.Input("tokens"),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=20, min=1, max=200,
                             tooltip="Flow integration steps; the model was validated with 20."),
            ],
            outputs=[BodyMotion.Output(display_name="motion")],
        )

    @classmethod
    def execute(cls, model, tokens, seed, steps) -> io.NodeOutput:
        body_tokens = tokens["tokens"]
        rotation = tokens.get("camera_rotation")
        if rotation is None:
            rotation = torch.eye(3).expand(body_tokens.shape[0], 3, 3)
        motion = sample(model, body_tokens, rotation, seed, steps)
        motion["fps"] = float(FRAME_RATE)
        motion["frame_start"] = int(tokens["frame_start"])
        return io.NodeOutput(motion)


class BodyMotion_ToMHR(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_ToMHR",
            display_name="Body Motion to MHR Pose",
            category="image/motion capture",
            description="Fits body motion onto SAM3D Body's MHR rig and outputs native MHR pose data for "
                        "SAM3D Body Render, Face Expression and Build Pose File. Body shape and hands come "
                        "from SAM3D's estimate in the token pass.",
            inputs=[
                SAM3DBodyModel.Input("sam3d_body_model"),
                BodyMotion.Input("motion"),
                BodyTokens.Input("tokens", tooltip="The tokens the motion was sampled from."),
                io.Int.Input("iterations", default=150, min=0, max=2000, advanced=True,
                             tooltip="Pose fitting steps. 0 keeps SAM3D's per-frame pose, only re-placed."),
                io.Float.Input("prior_weight", default=0.05, min=0.0, max=10.0, step=0.01, advanced=True,
                               tooltip="Pull of each joint toward SAM3D's own estimate; constrains joints the "
                                       "motion does not determine, such as limb twist."),
                io.Float.Input("smooth_weight", default=1.0, min=0.0, max=100.0, step=0.1, advanced=True,
                               tooltip="Penalty on frame-to-frame pose change."),
                io.Int.Input("anchor_window", default=15, min=0, max=600,
                             tooltip="Frames over which the body's position is pulled onto the person in the "
                                     "image. 0 keeps the motion's own trajectory, which can drift off the person; "
                                     "small values follow SAM3D's per-frame position closely."),
            ],
            outputs=[MHRPoseData.Output(display_name="mhr_pose_data")],
        )

    @classmethod
    def execute(cls, sam3d_body_model, motion, tokens, iterations, prior_weight, smooth_weight,
                anchor_window) -> io.NodeOutput:
        pose_data, residual = build_pose_data(sam3d_body_model, tokens, motion, tokens.get("camera_rotation"),
                                              iterations, prior_weight, smooth_weight, anchor_window)
        logging.info("Body motion to MHR: mean bone direction error %.1f degrees", residual)
        return io.NodeOutput(pose_data)


class BodyMotionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [BodyMotion_Loader, BodyMotion_ExtractTokens, BodyMotion_Sample, BodyMotion_ToMHR]


async def comfy_entrypoint() -> BodyMotionExtension:
    return BodyMotionExtension()
