"""Node definitions (schema and wiring only; algorithms live in the domain modules)."""

import logging

import torch
from typing_extensions import override

import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .body_tokens import camera_track_from_geometry, extract, intrinsics, person_boxes, track_span
from .mhr_fit import build_pose_data, map_pose_data
from .motion_network import FRAME_RATE, load_body_motion
from .motion_sampling import sample
from .smplh_rig import axis_angle_to_matrix, load_body_model, load_motion, pose_data, trans_from_pelvis

MODEL_FOLDER = "motion_capture"
BODY_MODEL_FOLDER = "body_models"

# Payload contracts (plain dicts of CPU float32 tensors):
#   SAM3D_BODY_TOKENS: tokens (T, token_width); frame_start (int); boxes (T, 4) xyxy person boxes;
#     intrinsics (3, 3) used for every frame; image_size (H, W); frame_count (frames in the clip);
#     observations: SAM3D's own estimate per token frame (dicts of numpy arrays).
#   CAMERA_TRACK: per clip frame, rotation (N, 3, 3) and translation (N, 3) world-to-camera
#     with OpenCV camera axes (translation in the source's units); intrinsics (N, 3, 3) in
#     source-frame pixels; image_size (H, W).
#   BODY_MOTION: rotations (T, 52, 3, 3) local joint rotations; joint_positions (T, 52, 3)
#     world (joint 0 is the pelvis); root_path (T, 3) smoothed ground-plane root with height; shape (16,); foot_contacts (T, 4);
#     fps (float); frame_start (int). World is y-up, metres.
BodyMotionModel = io.Custom("BODY_MOTION_MODEL")
BodyTokens = io.Custom("SAM3D_BODY_TOKENS")
BodyMotion = io.Custom("BODY_MOTION")
SAM3DBodyModel = io.Custom("SAM3D_BODY_MODEL")
SAM3TrackData = io.Custom("SAM3_TRACK_DATA")
MHRPoseData = io.Custom("MHR_POSE_DATA")
CameraTrack = io.Custom("CAMERA_TRACK")
DA3Geometry = io.Custom("DA3_GEOMETRY")
ExternalRigPoseData = io.Custom("KIMODO_POSE_DATA")  # native pose data for non-MHR rigs


def _span_rotation(camera_track, tokens):
    """The track's world-to-camera rotations for the token span, or None without a track."""
    if camera_track is None:
        return None
    height, width = tokens["image_size"]
    rotation, _ = track_span(camera_track, int(tokens["frame_start"]), tokens["tokens"].shape[0], height, width)
    return rotation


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
                CameraTrack.Input("camera_track", optional=True,
                                  tooltip="Camera for the same frames; its lens is used for SAM3D. "
                                          "Leave unconnected for a static camera."),
                io.Int.Input("object_index", default=0, min=0, max=255,
                             tooltip="Which tracked object (or detection per frame) is the person."),
                io.Float.Input("fov", default=0.0, min=0.0, max=180.0, step=0.1, advanced=True,
                               tooltip="Vertical FOV in degrees when no camera_track is connected. "
                                       "0 = diagonal-focal default, as in SAM3D Predict."),
                io.Int.Input("batch_size", default=64, min=1, max=512, advanced=True,
                             tooltip="Frames per SAM3D pass. Larger uses more VRAM."),
            ],
            outputs=[BodyTokens.Output(display_name="tokens")],
        )

    @classmethod
    def execute(cls, sam3d_body_model, image, object_index, fov, batch_size,
                track_data=None, bboxes=None, camera_track=None) -> io.NodeOutput:
        frame_start, boxes = person_boxes(image, track_data, bboxes, object_index)
        height, width = int(image.shape[1]), int(image.shape[2])
        if camera_track is not None:
            _, k = track_span(camera_track, frame_start, boxes.shape[0], height, width)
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
                                  tooltip="The camera track given to the token node. Leave unconnected for a "
                                          "static camera."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=20, min=1, max=200,
                             tooltip="Flow integration steps; the model was validated with 20."),
            ],
            outputs=[BodyMotion.Output(display_name="motion")],
        )

    @classmethod
    def execute(cls, model, tokens, seed, steps, camera_track=None) -> io.NodeOutput:
        body_tokens = tokens["tokens"]
        rotation = _span_rotation(camera_track, tokens)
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
                CameraTrack.Input("camera_track", optional=True,
                                  tooltip="The camera track used for sampling. Leave unconnected for a "
                                          "static camera."),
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
                anchor_window, camera_track=None) -> io.NodeOutput:
        pose_data, residual = build_pose_data(sam3d_body_model, tokens, motion, _span_rotation(camera_track, tokens),
                                              iterations, prior_weight, smooth_weight, anchor_window)
        logging.info("Body motion to MHR: mean bone direction error %.1f degrees", residual)
        return io.NodeOutput(pose_data)


class BodyMotion_CameraFromDA3(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_CameraFromDA3",
            display_name="DA3 Geometry to Camera Track",
            category="image/motion capture",
            description="Takes the per-frame camera from Run Depth Anything 3 (multiview mode) as a camera "
                        "track: world-to-camera rotation and translation, and intrinsics in source pixels.",
            inputs=[
                DA3Geometry.Input("da3_geometry",
                                  tooltip="Run Depth Anything 3 output in multiview mode (Small or Base model, "
                                          "pose_method cam_dec), for the same frames as the person."),
            ],
            outputs=[CameraTrack.Output(display_name="camera_track")],
        )

    @classmethod
    def execute(cls, da3_geometry) -> io.NodeOutput:
        return io.NodeOutput(camera_track_from_geometry(da3_geometry))


class BodyMotion_LoadSMPLH(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_LoadSMPLH",
            display_name="Load SMPL-H NPZ Motion",
            category="image/motion capture",
            description="Reads an SMPL-H motion .npz (poses, trans, betas) as pose data for "
                        "Create 3D Animation File. Root motion follows its camera_translation option.",
            inputs=[
                io.String.Input("motion_file", tooltip="Path to an SMPL-H motion .npz with poses, trans and betas."),
                _body_model_input(),
            ],
            outputs=[ExternalRigPoseData.Output(display_name="pose_data"), io.Float.Output(display_name="fps")],
        )

    @classmethod
    def execute(cls, motion_file, body_model) -> io.NodeOutput:
        model = load_body_model(folder_paths.get_full_path_or_raise(BODY_MODEL_FOLDER, body_model))
        poses, trans, betas, fps = load_motion(motion_file.strip().strip('"'))
        return io.NodeOutput(pose_data(model, axis_angle_to_matrix(poses), trans, betas), fps)


def _body_model_input():
    return io.Combo.Input(
        "body_model",
        options=[f for f in folder_paths.get_filename_list(BODY_MODEL_FOLDER) if f.lower().endswith(".npz")],
        tooltip="SMPL-H model .npz from models/body_models (or a mapped extra path).",
    )


class BodyMotion_ExchangeSMPLHPoseData(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_ExchangeSMPLHPoseData",
            display_name="Body Motion Exchange SMPL-H Pose Data",
            category="image/motion capture",
            description="Turns sampled body motion into SMPL-H pose data for Create 3D Animation File, in the "
                        "motion's own world (y-up, metres). Root motion follows its camera_translation option.",
            inputs=[BodyMotion.Input("motion"), _body_model_input()],
            outputs=[ExternalRigPoseData.Output(display_name="pose_data"), io.Float.Output(display_name="fps")],
        )

    @classmethod
    def execute(cls, motion, body_model) -> io.NodeOutput:
        model = load_body_model(folder_paths.get_full_path_or_raise(BODY_MODEL_FOLDER, body_model))
        betas = motion["shape"].double().numpy()
        pelvis = motion["joint_positions"][:, 0].double().numpy()  # root_path is the smoothed ground track
        trans = trans_from_pelvis(model, betas, pelvis)
        return io.NodeOutput(pose_data(model, motion["rotations"].double().numpy(), trans, betas), motion["fps"])


class BodyMotion_ExchangeSAM3DBodyPoseData(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BodyMotion_ExchangeSAM3DBodyPoseData",
            display_name="Body Motion Exchange Sam3d Body Pose Data",
            category="image/motion capture",
            description="Maps sampled body motion straight onto SAM3D Body's MHR rig, joint by joint, in the "
                        "motion's own world (no camera, no fit). For Create 3D Animation File; root motion "
                        "follows its camera_translation option.",
            inputs=[SAM3DBodyModel.Input("sam3d_body_model"), BodyMotion.Input("motion"), _body_model_input()],
            outputs=[MHRPoseData.Output(display_name="mhr_pose_data"), io.Float.Output(display_name="fps")],
        )

    @classmethod
    def execute(cls, sam3d_body_model, motion, body_model) -> io.NodeOutput:
        smplh = load_body_model(folder_paths.get_full_path_or_raise(BODY_MODEL_FOLDER, body_model))
        return io.NodeOutput(map_pose_data(sam3d_body_model, motion, smplh), motion["fps"])


class BodyMotionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [BodyMotion_Loader, BodyMotion_CameraFromDA3, BodyMotion_ExtractTokens, BodyMotion_Sample,
                BodyMotion_ToMHR, BodyMotion_ExchangeSMPLHPoseData,
                BodyMotion_ExchangeSAM3DBodyPoseData, BodyMotion_LoadSMPLH]


async def comfy_entrypoint() -> BodyMotionExtension:
    return BodyMotionExtension()
