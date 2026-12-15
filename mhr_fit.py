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

Direct mapping (map_pose_data) skips the camera and the fit: each mapped MHR joint takes
its SMPL-H joint's world rotation, corrected once for the two rigs' different rest poses,
and the body stays in the motion's own world.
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
from comfy_extras.sam3d_body.export.glb_shared import bind_skel_state, extract_rig_static, zero_pose_rest_verts
from comfy_extras.sam3d_body.utils import compute_canonical_colors, compute_hand_vert_mask

from .smplh_rig import SMPLH_PARENTS, global_rotations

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


# Direct mapping: (rig joint, rig direction (from, to), SMPL-H joint, SMPL-H direction (from, to)).
# Directions are the bone each joint rotates, used to correct for the rest poses (MHR rests
# in an A-pose, SMPL-H in a T-pose; both y-up, facing +z, left at +x). Rig joints not listed
# move rigidly with their parent.
def _finger(rig_chain, motion_chain):
    """Rig chain (base, middle, end, tip) onto SMPL-H (base, middle, end); the last bone has no SMPL-H tip."""
    (a, b, c, tip), (f1, f2, f3) = rig_chain, motion_chain
    return ((a, (a, b), f1, (f1, f2)), (b, (b, c), f2, (f2, f3)), (c, (c, tip), f3, (f2, f3)))


# Only the arms and hands rest in different poses (MHR A-pose, SMPL-H T-pose); elsewhere both
# rigs rest upright and differ only in joint placement, so those joints copy rotations as is.
_REST_CORRECTED_ARMS = (75, 76, 39, 40)  # upper arms, forearms
_MAP_BODY = (
    (1, (1, 37), 0, (0, 9)),                                   # pelvis
    (35, (35, 36), 3, (3, 6)), (36, (36, 37), 6, (6, 9)), (37, (37, 110), 9, (9, 12)),  # spine
    (110, (110, 113), 12, (12, 15)), (113, (110, 113), 15, (12, 15)),                   # neck, head
    (2, (2, 3), 1, (1, 4)), (3, (3, 4), 4, (4, 7)), (4, (4, 7), 7, (7, 10)),           # left leg
    (18, (18, 19), 2, (2, 5)), (19, (19, 20), 5, (5, 8)), (20, (20, 23), 8, (8, 11)),  # right leg
    (74, (74, 75), 13, (13, 16)), (75, (75, 76), 16, (16, 18)), (76, (76, 78), 18, (18, 20)),  # left arm
    (38, (38, 39), 14, (14, 17)), (39, (39, 40), 17, (17, 19)), (40, (40, 42), 19, (19, 21)),  # right arm
)
_MAP_FINGERS = (
    # left hand (rig wrist 78, SMPL-H wrist 20): pinky, ring, middle, index, thumb
    *_finger((80, 81, 82, 83), (28, 29, 30)), *_finger((84, 85, 86, 87), (31, 32, 33)),
    *_finger((88, 89, 90, 91), (25, 26, 27)), *_finger((92, 93, 94, 95), (22, 23, 24)),
    *_finger((97, 98, 99, 100), (34, 35, 36)),
    # right hand (rig wrist 42, SMPL-H wrist 21)
    *_finger((44, 45, 46, 47), (43, 44, 45)), *_finger((48, 49, 50, 51), (46, 47, 48)),
    *_finger((52, 53, 54, 55), (40, 41, 42)), *_finger((56, 57, 58, 59), (37, 38, 39)),
    *_finger((61, 62, 63, 64), (49, 50, 51)),
)
_FINGER_JOINTS = frozenset(j for j, *_ in _MAP_FINGERS)
# Wrists: (rig wrist, SMPL-H wrist, rig finger bases, SMPL-H finger bases), aligned as a whole hand.
_MAP_WRISTS = (
    (78, 20, (80, 84, 88, 92, 97), (28, 31, 25, 22, 34)),
    (42, 21, (44, 48, 52, 56, 61), (43, 46, 40, 37, 49)),
)
_RIG_PELVIS = 1
_RIG_ANKLES = (4, 20)
_FLIP = np.array([1.0, -1.0, -1.0])  # rig y-up <-> native camera axes (y and z negated)


def _unit(v):
    return v / np.linalg.norm(v)


def _between(a, b):
    """Smallest rotation taking unit vector a onto unit vector b."""
    axis, cos = np.cross(a, b), float(np.dot(a, b))
    if cos < -1.0 + 1e-9:  # opposite: any perpendicular axis
        axis = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        axis = _unit(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + cos)


def _quat_to_matrix(q):
    """(..., 4) x y z w -> (..., 3, 3)."""
    x, y, z, w = (q[..., i] for i in range(4))
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def _rest_alignment(parents, bind_pos, smplh_rest):
    """Per mapped rig joint: (SMPL-H joint, rotation taking the rig's rest bone onto SMPL-H's rest bone).

    Torso, neck, head, clavicles and legs take no correction. Arm corrections compose down
    the chain (a forearm starts from its upper arm's), so twist stays consistent along a limb;
    wrists are aligned from all five finger bases at once, and fingers start from their wrist.
    """
    entries = {j: (k, rf, mf) for j, rf, k, mf in _MAP_BODY + _MAP_FINGERS}
    wrists = {w: (k, rb, mb) for w, k, rb, mb in _MAP_WRISTS}
    align = {}
    for j in sorted(set(entries) | set(wrists), key=lambda i: _depth(parents, i)):
        a = parents[j]
        while a >= 0 and a not in align:
            a = parents[a]
        base = align[a][1] if a >= 0 else np.eye(3)
        if j in entries and j not in _REST_CORRECTED_ARMS and j not in _FINGER_JOINTS:
            align[j] = (entries[j][0], np.eye(3))
            continue
        if j in wrists:
            k, rig_bases, motion_bases = wrists[j]
            p = bind_pos[list(rig_bases)] - bind_pos[j]
            q = smplh_rest[list(motion_bases)] - smplh_rest[k]
            align[j] = (k, _kabsch(p, q))
            continue
        k, (rf, rt), (mf, mt) = entries[j]
        rig_dir = base @ _unit(bind_pos[rt] - bind_pos[rf])
        align[j] = (k, _between(rig_dir, _unit(smplh_rest[mt] - smplh_rest[mf])) @ base)
    return align


def _depth(parents, j):
    d = 0
    while parents[j] >= 0:
        j, d = parents[j], d + 1
    return d


def _motion_rest_pose(world_rot, joints):
    """SMPL-H rest joint positions (J, 3) recovered from the motion itself.

    Each bone's rest offset is its posed offset with the parent's world rotation undone,
    averaged over frames; offsets chained from the root give the rest pose.
    """
    rest = np.zeros((len(SMPLH_PARENTS), 3))
    for j, p in enumerate(SMPLH_PARENTS):
        if p >= 0:
            posed = joints[:, j] - joints[:, p]
            rest[j] = rest[p] + np.einsum("tji,tj->ti", world_rot[:, p], posed).mean(0)
    return rest


def map_pose_data(sam3d_patcher, motion):
    """MHR_POSE_DATA for body motion by direct joint mapping, in the motion's world (y-up, metres)."""
    comfy.model_management.load_models_gpu([sam3d_patcher])
    inner = sam3d_patcher.model
    head = inner.head_pose
    parents = extract_rig_static(sam3d_patcher)["parents"].astype(np.int64)
    bind = bind_skel_state(sam3d_patcher).astype(np.float64)
    bind_pos, bind_rot = bind[:, :3] * 0.01, _quat_to_matrix(bind[:, 3:7])
    shape = np.zeros(head.mhr.NUM_IDENTITY, dtype=np.float32)
    rig_floor = zero_pose_rest_verts(sam3d_patcher, shape)[:, 1].min()

    world_rot = global_rotations(SMPLH_PARENTS, motion["rotations"].double().numpy())
    motion_joints = motion["joint_positions"].double().numpy()
    align = _rest_alignment(parents, bind_pos, _motion_rest_pose(world_rot, motion_joints))

    frames, joints = world_rot.shape[0], len(parents)
    delta = np.empty((frames, joints, 3, 3))  # world rotation of each rig joint away from its rest
    pos = np.empty((frames, joints, 3))
    for j in sorted(range(joints), key=lambda i: _depth(parents, i)):
        p = parents[j]
        if j in align:
            k, a = align[j]
            delta[:, j] = world_rot[:, k] @ a
        else:
            delta[:, j] = delta[:, p] if p >= 0 else np.eye(3)
        pos[:, j] = bind_pos[j] if p < 0 else pos[:, p] + delta[:, p] @ (bind_pos[j] - bind_pos[p])
    global_rot = delta @ bind_rot

    # Pelvis on the motion's pelvis path, shifted vertically so that at the clip's lowest
    # ankle the rig's foot rests flat on the floor (y = 0), as it does in the rig's rest pose.
    pelvis = motion_joints[:, 0].copy()
    ankles = pos[:, list(_RIG_ANKLES), 1] - pos[:, _RIG_PELVIS, 1][:, None] + pelvis[:, 1][:, None]
    pelvis[:, 1] += (bind_pos[_RIG_ANKLES[0], 1] - rig_floor) - ankles.min()
    root_offset = (pelvis - bind_pos[_RIG_PELVIS]) * _FLIP

    expr = np.zeros(head.num_face_comps, dtype=np.float32)
    all_frames = [[{
        "pred_global_rots": global_rot[t].astype(np.float32),
        "pred_joint_coords": (pos[t] * _FLIP).astype(np.float32),
        "pred_cam_t": root_offset[t].astype(np.float32),
        "shape_params": shape, "expr_params": expr,
    }] for t in range(frames)]
    return {
        "frames": all_frames,
        "faces": head.faces_np(),
        "canonical_colors": compute_canonical_colors(inner),
        "hand_vert_mask": compute_hand_vert_mask(inner),
    }
