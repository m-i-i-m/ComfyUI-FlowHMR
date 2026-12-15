"""Fit body motion onto native SAM3D Body's MHR rig and emit MHR_POSE_DATA.

1. Place the motion in the camera: one rotation (plus a translation per frame when
   the camera moves) maps the motion's world joints onto SAM3D's per-frame
   camera-space keypoints from the token pass, by least squares.
2. Fit MHR pose per frame: starting from SAM3D's own estimate, adjust global
   rotation and body pose so MHR's limb, spine and girdle directions match the
   motion's. Directions, not positions, are matched, so the two skeletons' joint
   definitions and proportions need not agree. Body shape and scale are SAM3D's
   median over the clip; hands are SAM3D's per frame; face is neutral.
3. Run the native MHR head on the fitted parameters, translate the body so its hip
   centre follows the placed motion, and pack frames the way native prediction does.
   A rigid placement keeps the motion's own trajectory but lets slow drift move the
   body off the person in the image; an optional low-pass correction pulls the hip
   centre toward SAM3D's per-frame position over a window, keeping the motion's
   short-term movement and SAM3D's long-term image alignment.
"""

import numpy as np
import torch

import comfy.model_management
from comfy.ldm.sam3d_body.mhr.mhr_rig import (  # native rig internals, reused so the fit matches its FK exactly
    _euler_xyz_to_quat,
    _global_skel_state_from_local,
    _quat_multiply,
)
from comfy.ldm.sam3d_body.mhr.mhr_utils import mhr_param_hand_idxs
from comfy_extras.sam3d_body.utils import compute_canonical_colors, compute_hand_vert_mask

# Correspondences, as (motion joint, MHR rig joint). Motion joints use the SMPL-H body
# order; MHR rig joints were identified from the rig's keypoint regressor and rest pose.
_MOTION_HIPS = (1, 2)            # left, right
_RIG_HIPS = (2, 18)
_RIG_NECK = 110
# Bones as ((motion from, motion to), (rig from, rig to)); -1 means hip centre.
_BONES = (
    ((1, 4), (2, 3)), ((2, 5), (18, 19)),        # thighs
    ((4, 7), (3, 4)), ((5, 8), (19, 20)),        # shins
    ((7, 10), (4, 7)), ((8, 11), (20, 23)),      # feet
    ((16, 18), (75, 76)), ((17, 19), (39, 40)),  # upper arms
    ((18, 20), (76, 78)), ((19, 21), (40, 42)),  # forearms
    ((2, 1), (18, 2)),                           # hip line, right to left
    ((17, 16), (39, 75)),                        # shoulder line, right to left
    ((-1, 12), (-1, _RIG_NECK)),                 # spine
    ((12, 15), (_RIG_NECK, 113)),                # neck to head
)
# Motion joints and MHR70 keypoints used to place the motion in the camera.
_PLACE_MOTION = (1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21)
_PLACE_KEYPOINT = (9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 62, 41)
_KEYPOINT_HIPS = (9, 10)  # MHR70 left/right hip keypoints
_KEYPOINTS_BODY = 70  # native splits the 308 regressed keypoints into 70 body/hand + face
# Optimizer step, in the pose parameters' units (radians): about one degree, small next to
# joint ranges so the fit moves smoothly away from SAM3D's estimate.
_FIT_STEP = 0.02
_JAW = 3              # trailing body-pose entries native always zeroes (not passed to the rig)


def _low_pass(values, window):
    """Gaussian moving average over time (T, ...); the window spans about +-2 standard deviations."""
    sigma = window / 4.0
    radius = int(np.ceil(3 * sigma))  # kernel support of +-3 standard deviations
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, [(radius, radius)] + [(0, 0)] * (values.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, padded)


def _kabsch(p, q):
    """Rotation r minimizing sum |r p - q|^2 over centred point sets (N, 3)."""
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def place_in_camera(world_joints, observations, relative_rotation):
    """Camera-space joints (T, J, 3) for the motion.

    world_joints (T, J, 3); observations per frame (SAM3D estimates); relative_rotation
    (T, 3, 3) camera rotation relative to the first frame, or None for a static camera.
    """
    x = world_joints[:, list(_PLACE_MOTION)].astype(np.float64)
    c = np.stack([o["pred_keypoints_3d"][list(_PLACE_KEYPOINT)] + o["pred_cam_t"] for o in observations])
    c = c.astype(np.float64)
    if relative_rotation is None:
        xm, cm = x.reshape(-1, 3).mean(0), c.reshape(-1, 3).mean(0)
        a = _kabsch((x - xm).reshape(-1, 3), (c - cm).reshape(-1, 3))
        return (world_joints.astype(np.float64) - xm) @ a.T + cm
    rel = relative_rotation.astype(np.float64)
    xm, cm = x.mean(1, keepdims=True), c.mean(1, keepdims=True)
    c_local = np.einsum("tji,tkj->tki", rel, c - cm)  # undo each frame's camera rotation
    a = _kabsch((x - xm).reshape(-1, 3), c_local.reshape(-1, 3))
    rotated = np.einsum("tij,tkj->tki", rel, (world_joints.astype(np.float64) - xm) @ a.T)
    return rotated + cm


class _RigJoints:
    """Differentiable MHR joint positions (camera axes, metres) from pose parameters.

    Holds plain copies of the rig tensors it needs, so it works under ComfyUI's
    inference mode, and mirrors native parameter assembly (hands and scales fixed).
    """

    def __init__(self, head, hand_pose, scale, device):
        rig = head.mhr
        copy = lambda t, dtype=torch.float32: t.detach().to(device=device, dtype=dtype).clone()
        self.param_transform = copy(rig.param_transform)
        self.offsets = copy(rig.skel_joint_translation_offsets)
        self.prerotations = copy(rig.skel_joint_prerotations)
        self.levels = [(copy(s, torch.long), copy(t, torch.long)) for s, t in rig._pmi_levels(device)]
        frames = hand_pose.shape[0]
        with torch.no_grad():
            empty = torch.zeros((frames, 136), device=device)
            self.hand_values = copy(head.replace_hands_in_pose(empty.clone(), hand_pose.to(device)))
            mask = torch.zeros(136, dtype=torch.bool, device=device)
            mask[copy(head.hand_joint_idxs_left, torch.long)] = True
            mask[copy(head.hand_joint_idxs_right, torch.long)] = True
            self.hand_mask = mask
            scales = head.scale_mean[None].to(device) + scale.to(device) @ head.scale_comps.to(device)
            self.scales = copy(scales.expand(frames, -1))
        self.identity_pad = torch.zeros((frames, rig.NUM_IDENTITY), device=device)
        self.joint_count = rig.NUM_JOINTS

    def __call__(self, global_rot, body_pose):
        frames = global_rot.shape[0]
        # Native keeps 130 body-pose entries for the rig (the rest are the always-zero jaw).
        full = torch.cat((torch.zeros_like(global_rot), global_rot, body_pose[:, :130]), dim=1)
        full = torch.where(self.hand_mask, self.hand_values, full)
        cat_in = torch.cat((full, self.scales, self.identity_pad), dim=1)
        jp = (cat_in @ self.param_transform.T).view(frames, self.joint_count, 7)
        local_t = jp[..., :3] + self.offsets
        local_q = _quat_multiply(self.prerotations.expand(frames, -1, -1), _euler_xyz_to_quat(jp[..., 3:6]))
        local_s = torch.exp2(jp[..., 6:7])
        state = _global_skel_state_from_local(torch.cat((local_t, local_q, local_s), -1), self.levels)
        joints = state[..., :3] / 100.0
        return joints * joints.new_tensor([1.0, -1.0, -1.0])


def _directions(points, bones, side):
    """Unit bone vectors (T, B, 3); side 0 = motion indices, 1 = rig indices."""
    hips = _MOTION_HIPS if side == 0 else _RIG_HIPS
    centre = points[:, list(hips)].mean(1)
    def at(i):
        return centre if i == -1 else points[:, i]
    vec = torch.stack([at(b[side][1]) - at(b[side][0]) for b in bones], 1)
    return vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def fit_pose(head, observations, targets, iterations, prior_weight, smooth_weight, device):
    """Fitted (global_rot (T, 3), body_pose (T, 133)) starting from SAM3D's estimates.

    Runs outside inference mode (ComfyUI executes nodes under it) so the fit can take
    gradients; every tensor it touches is created here as an ordinary tensor.
    """
    with torch.inference_mode(False), torch.enable_grad():
        obs = lambda key: torch.from_numpy(np.stack([o[key] for o in observations])).float()
        global_rot0 = torch.from_numpy(np.unwrap(obs("global_rot").numpy(), axis=0)).float().to(device)
        body_pose0 = obs("body_pose_params").to(device)
        shape = obs("shape_params").median(0).values
        scale = obs("scale_params").median(0).values
        hands = obs("hand_pose_params")

        rig = _RigJoints(head, hands, scale[None], device)
        free = torch.ones(body_pose0.shape[1], dtype=torch.bool, device=device)
        free[list(mhr_param_hand_idxs)] = False
        free[-_JAW:] = False
        target_dirs = _directions(torch.from_numpy(targets).float().to(device), _BONES, 0)

        global_rot = global_rot0.clone().requires_grad_(True)
        body_free = body_pose0[:, free].clone().requires_grad_(True)
        start = body_free.detach().clone()
        optim = torch.optim.Adam([global_rot, body_free], lr=_FIT_STEP)

        def pose(free_values):
            body = body_pose0.clone()
            body[:, free] = free_values
            return body

        for _ in range(iterations):
            comfy.model_management.throw_exception_if_processing_interrupted()
            dirs = _directions(rig(global_rot, pose(body_free)), _BONES, 1)
            loss = (1.0 - (dirs * target_dirs).sum(-1)).mean()
            loss = loss + prior_weight * (body_free - start).pow(2).mean()
            if global_rot.shape[0] > 1:
                loss = loss + smooth_weight * ((global_rot[1:] - global_rot[:-1]).pow(2).mean()
                                               + (body_free[1:] - body_free[:-1]).pow(2).mean())
            optim.zero_grad()
            loss.backward()
            optim.step()

        with torch.no_grad():
            body = pose(body_free)
            dirs = _directions(rig(global_rot, body), _BONES, 1)
            residual = torch.rad2deg(torch.acos((dirs * target_dirs).sum(-1).clamp(-1, 1))).mean().item()
        return global_rot.detach(), body.detach(), shape, scale, hands, residual


@torch.no_grad()
def build_pose_data(sam3d_patcher, tokens, motion, camera_rotation, iterations, prior_weight, smooth_weight,
                    anchor_window):
    """MHR_POSE_DATA for the token span (other frames empty) and the mean fit residual (degrees)."""
    comfy.model_management.load_models_gpu([sam3d_patcher])
    inner = sam3d_patcher.model
    head = inner.head_pose
    device = sam3d_patcher.load_device
    observations = tokens["observations"]
    frames = len(observations)
    world = motion["joint_positions"].numpy()
    if world.shape[0] != frames:
        raise ValueError(f"motion has {world.shape[0]} frames but the token pass has {frames}")
    relative = None
    if camera_rotation is not None:
        rot = camera_rotation.double().numpy()
        relative = rot @ rot[0].T
    targets = place_in_camera(world, observations, relative)

    global_rot, body_pose, shape, scale, hands, residual = fit_pose(
        head, observations, targets, iterations, prior_weight, smooth_weight, device)

    zeros = lambda n: torch.zeros((frames, n), device=device)
    verts, kp, jcoords, model_params, rots = head.mhr_forward(
        global_trans=zeros(3), global_rot=global_rot, body_pose_params=body_pose,
        hand_pose_params=hands.to(device), scale_params=scale[None].expand(frames, -1).to(device),
        shape_params=shape[None].expand(frames, -1).to(device), expr_params=zeros(head.num_face_comps),
        return_keypoints=True, return_joint_coords=True, return_model_params=True, return_joint_rotations=True)
    flip = verts.new_tensor([1.0, -1.0, -1.0])
    verts, kp, jcoords = verts * flip, kp * flip, jcoords * flip
    hip_target = torch.from_numpy(targets[:, list(_MOTION_HIPS)].mean(1)).float().to(device)
    if anchor_window > 0:
        seen = np.stack([o["pred_keypoints_3d"][list(_KEYPOINT_HIPS)].mean(0) + o["pred_cam_t"] for o in observations])
        drift = _low_pass(seen - hip_target.cpu().double().numpy(), anchor_window)
        hip_target = hip_target + torch.from_numpy(drift).float().to(device)
    cam_t = hip_target - jcoords[:, list(_RIG_HIPS)].mean(1)

    k = tokens["intrinsics"].to(device)
    def project(points):
        p = points + cam_t[:, None]
        return torch.stack((k[0, 0] * p[..., 0] / p[..., 2] + k[0, 2], k[1, 1] * p[..., 1] / p[..., 2] + k[1, 2]), -1)

    out = lambda t: t.float().cpu().numpy()
    kp_body, kp_face = kp[:, :_KEYPOINTS_BODY], kp[:, _KEYPOINTS_BODY:]
    arrays = {
        "pred_keypoints_3d": out(kp_body), "pred_keypoints_2d": out(project(kp_body)),
        "pred_face_keypoints_3d": out(kp_face), "pred_face_keypoints_2d": out(project(kp_face)),
        "pred_vertices": out(verts), "pred_cam_t": out(cam_t), "global_rot": out(global_rot),
        "body_pose_params": out(body_pose), "hand_pose_params": out(hands),
        "pred_joint_coords": out(jcoords), "pred_global_rots": out(rots), "mhr_model_params": out(model_params),
    }
    shape_np, scale_np = out(shape), out(scale)
    expr = np.zeros(head.num_face_comps, dtype=np.float32)
    focal = np.float32(k[0, 0].item())
    pose_raw = np.zeros(6 + head.body_cont_dim, dtype=np.float32)  # native zeroes it once pose is re-solved

    start = tokens["frame_start"]
    all_frames = [[] for _ in range(tokens["frame_count"])]
    for t, o in enumerate(observations):
        person = {name: values[t] for name, values in arrays.items()}
        person.update(bbox=o["bbox"], focal_length=focal, shape_params=shape_np, scale_params=scale_np,
                      expr_params=expr, mask=None, pred_pose_raw=pose_raw)
        for side in ("lhand_bbox", "rhand_bbox"):
            if side in o:
                person[side] = o[side]
        all_frames[start + t] = [person]

    height, width = tokens["image_size"]
    pose_data = {
        "frames": all_frames,
        "faces": head.faces_np(),
        "image_size": (int(height), int(width)),
        "canonical_colors": compute_canonical_colors(inner),
        "hand_vert_mask": compute_hand_vert_mask(inner),
    }
    return pose_data, residual
