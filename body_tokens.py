"""Per-frame SAM3D Body conditioning tokens for one tracked person.

A token is the decoder's first output token (the pose token) from three passes of
native SAM3D Body: the first body-decoder pass on the person crop, and the hand
decoder on the left-hand crop (mirrored image) and the right-hand crop. They are
concatenated body | left | right.

Native full inference is run unchanged through ComfyUI's batched SAM3D helper. The
tokens are read by reversible object patches on a clone of the caller's model
patcher, wrapping the two decoders' forward. The shared model is never modified in
place; the patches are removed whenever ComfyUI unloads the clone, and record
nothing outside an extraction.
"""

import numpy as np
import torch

import comfy.model_management
import comfy.utils
from comfy_extras.sam3d_body.utils import (
    cam_int_from_fov,
    image_to_uint8,
    inputs_from_sam3_track,
    run_batched_single_chunk,
)


class _DecoderTap:
    """Records the pose token of each decoder call while active."""

    def __init__(self):
        self.calls = None  # list while recording

    def wrap(self, forward):
        def tapped(*args, **kwargs):
            out = forward(*args, **kwargs)
            if self.calls is not None:
                self.calls.append(out[0][:, 0].detach().float())
            return out
        return tapped


def _interpolate_gaps(boxes, present):
    """Fill frames without a box by linear interpolation between the nearest present frames."""
    idx = torch.nonzero(present).flatten()
    frames = torch.arange(boxes.shape[0], dtype=torch.float32)
    out = boxes.clone()
    for c in range(4):
        out[:, c] = torch.from_numpy(np.interp(frames.numpy(), idx.float().numpy(), boxes[idx, c].numpy())).float()
    return out


def person_boxes(image, track_data, bboxes, object_index):
    """xyxy box per frame for one person over the span where it is visible.

    Precedence matches native SAM3D prediction: SAM3 track, then detector boxes, then
    the full frame. Frames inside the span where the person is missing get an
    interpolated box. Returns (frame_start, boxes (T, 4)).
    """
    frames, height, width, _ = image.shape
    boxes = torch.zeros((frames, 4), dtype=torch.float32)
    present = torch.zeros(frames, dtype=torch.bool)

    track_boxes, track_masks = (None, None)
    if track_data is not None:
        track_boxes, track_masks = inputs_from_sam3_track(track_data, frames, height, width)
    if track_boxes is not None:
        count = track_boxes[0].shape[0]
        if object_index >= count:
            raise ValueError(f"object_index {object_index} but the track has {count} objects")
        for f in range(frames):
            if bool(track_masks[f][object_index].any()):
                boxes[f] = track_boxes[f][object_index]
                present[f] = True
    elif bboxes:
        per_frame = bboxes if isinstance(bboxes, list) else [bboxes]
        if per_frame and isinstance(per_frame[0], dict):
            per_frame = [per_frame]
        if len(per_frame) == 1:
            per_frame = per_frame * frames
        for f in range(min(frames, len(per_frame))):
            dets = per_frame[f]
            if isinstance(dets, dict):
                dets = [dets]
            if object_index < len(dets):
                d = dets[object_index]
                boxes[f] = torch.tensor([d["x"], d["y"], d["x"] + d["width"], d["y"] + d["height"]])
                present[f] = True
    else:
        boxes[:] = torch.tensor([0.0, 0.0, float(width), float(height)])
        present[:] = True

    seen = torch.nonzero(present).flatten()
    if seen.numel() == 0:
        raise ValueError("The selected person is not visible in any frame")
    start, stop = int(seen[0]), int(seen[-1]) + 1
    span_boxes = _interpolate_gaps(boxes[start:stop], present[start:stop])
    return start, span_boxes


def intrinsics(height, width, fov):
    """(3, 3) intrinsics native SAM3D uses: from a vertical FOV, or the diagonal-focal default."""
    k = cam_int_from_fov(height, width, fov)
    if k is not None:
        return k[0]
    focal = (height ** 2 + width ** 2) ** 0.5
    return torch.tensor([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


def camera_track_from_geometry(geometry):
    """CAMERA_TRACK for every frame of native Depth Anything 3 multi-view geometry.

    Keeps DA3's per-frame world-to-camera rotation and translation (OpenCV camera axes;
    translation in DA3's own, non-metric units) and its per-frame intrinsics rescaled to
    source-frame pixels. DA3 reports intrinsics in the pixel space it ran at, with the
    principal point at that image's centre; the ratio of the source centre to that
    principal point gives the rescale per axis.
    """
    if geometry.get("mode") != "multiview" or "extrinsics" not in geometry:
        raise ValueError("da3_geometry needs Run Depth Anything 3 in multiview mode (Small or Base model)")
    extrinsics = geometry["extrinsics"][0].float()
    k = geometry["intrinsics"][0].float().clone()
    if not torch.isfinite(extrinsics).all():
        raise ValueError("da3_geometry has no valid camera; use pose_method cam_dec")
    height, width = (int(v) for v in geometry["image"].shape[1:3])
    sx, sy = (width / 2.0) / k[:, 0, 2], (height / 2.0) / k[:, 1, 2]
    k[:, 0, 0], k[:, 0, 2] = k[:, 0, 0] * sx, width / 2.0
    k[:, 1, 1], k[:, 1, 2] = k[:, 1, 1] * sy, height / 2.0
    return {
        "rotation": extrinsics[:, :, :3].contiguous(),
        "translation": extrinsics[:, :, 3].contiguous(),
        "intrinsics": k,
        "image_size": (height, width),
    }


def track_span(camera_track, frame_start, frames, height, width):
    """The camera track's rotations (frames, 3, 3) for the token span and one (3, 3) lens
    for SAM3D, which takes a single intrinsics matrix: the span's median."""
    if tuple(camera_track["image_size"]) != (height, width):
        raise ValueError("camera_track must come from frames of the same size as the image")
    if camera_track["rotation"].shape[0] < frame_start + frames:
        raise ValueError(f"camera_track has {camera_track['rotation'].shape[0]} frames; "
                         f"the person is tracked up to frame {frame_start + frames}")
    rotation = camera_track["rotation"][frame_start:frame_start + frames]
    return rotation, camera_track["intrinsics"][frame_start:frame_start + frames].median(dim=0).values


# Fields of SAM3D's own per-frame estimate kept for fitting motion back onto MHR.
OBSERVATION_FIELDS = ("bbox", "focal_length", "pred_cam_t", "global_rot", "body_pose_params",
                      "hand_pose_params", "scale_params", "shape_params", "pred_keypoints_3d",
                      "lhand_bbox", "rhand_bbox")


@torch.no_grad()
def extract(sam3d_patcher, image, frame_start, boxes, cam_int, batch_size):
    """Tokens (T, 3 * decoder_width) float32 CPU for frames frame_start .. frame_start + T - 1,
    and SAM3D's per-frame estimate for the same frames (dicts of OBSERVATION_FIELDS).
    cam_int is (1, 3, 3) intrinsics, or None for SAM3D's diagonal-focal default."""
    body_tap, hand_tap = _DecoderTap(), _DecoderTap()
    patcher = sam3d_patcher.clone()
    patcher.add_object_patch("decoder.forward", body_tap.wrap(patcher.get_model_object("decoder.forward")))
    patcher.add_object_patch("decoder_hand.forward", hand_tap.wrap(patcher.get_model_object("decoder_hand.forward")))

    inner = patcher.model
    frames = boxes.shape[0]
    chunk = max(1, min(int(batch_size), frames))
    comfy.model_management.load_models_gpu(
        [patcher], memory_required=inner.memory_used_forward(chunk, True))

    tokens, observations = [], []
    progress = comfy.utils.ProgressBar(frames)
    for lo in range(0, frames, chunk):
        comfy.model_management.throw_exception_if_processing_interrupted()
        hi = min(frames, lo + chunk)
        crops = [image_to_uint8(image[frame_start + f]) for f in range(lo, hi)]
        per_frame_boxes = [boxes[f][None] for f in range(lo, hi)]
        body_tap.calls, hand_tap.calls = [], []
        try:
            estimates = run_batched_single_chunk(inner, crops, per_frame_boxes, None, inner.image_size, "full", 1,
                                                 cam_int=cam_int)
            body_calls, hand_calls = body_tap.calls, hand_tap.calls
        finally:
            body_tap.calls, hand_tap.calls = None, None
        n = hi - lo
        # Full inference: body pass, one batched hand pass (left crops then right), then a
        # body re-prompt pass. Only the first body pass and the hand pass are conditioning.
        if not body_calls or not hand_calls or hand_calls[0].shape[0] != 2 * n or body_calls[0].shape[0] != n:
            raise RuntimeError("SAM3D Body did not produce the expected body and hand decoder passes")
        tokens.append(torch.cat((body_calls[0], hand_calls[0][:n], hand_calls[0][n:]), dim=-1).cpu())
        observations.extend({k: v for k, v in persons[0].items() if k in OBSERVATION_FIELDS} for persons in estimates)
        progress.update(n)
    return torch.cat(tokens), observations
