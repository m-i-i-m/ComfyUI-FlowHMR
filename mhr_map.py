"""Map body motion onto native SAM3D Body's MHR rig and emit MHR_POSE_DATA.

Each mapped MHR joint takes its SMPL-H joint's world rotation. Only the arms and hands are
corrected for the rigs' different rest poses; the rest copy rotations unchanged. There is
no camera and no fit: the body stays in the motion's own world (y-up, metres).
"""

import numpy as np
import torch

import comfy.model_management
from comfy_extras.sam3d_body.export.glb_shared import (bind_skel_state, extract_rig_static, global_skel_state_per_frame,
                                                       zero_pose_rest_verts)
from comfy_extras.sam3d_body.utils import compute_canonical_colors, compute_hand_vert_mask

from .smplh_rig import SMPLH_PARENTS, global_rotations


def _kabsch(p, q):
    """Rotation r minimizing sum |r p - q|^2 over centred point sets (N, 3)."""
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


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
_REST_CORRECTED_ARMS = (74, 75, 76, 38, 39, 40)  # clavicles, upper arms, forearms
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

    Torso, neck, head and legs take no correction. Arm corrections compose down the chain
    from the clavicle (a forearm starts from its upper arm's), so twist stays consistent along a limb;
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


def _scaled_rest(head, shape, scale):
    """Zero-pose rig with this shape and scale: bind skel state (J, 8) in cm and the lowest
    rest vertex height in metres."""
    rig = head.mhr
    device, dtype = head.scale_mean.device, head.scale_mean.dtype
    scales = head.scale_mean + torch.from_numpy(scale).to(device, dtype) @ head.scale_comps
    model_params = torch.zeros(1, 204, device=device, dtype=dtype)
    model_params[0, -scales.shape[0]:] = scales
    verts, skel = rig(torch.from_numpy(shape)[None].to(device, dtype), model_params,
                      torch.zeros(1, head.num_face_comps, device=device, dtype=dtype), apply_correctives=False)
    return skel[0].double().cpu().numpy(), float(verts[0, :, 1].min()) / 100.0


def _with_hand_rest(motion_rest, hand_rest):
    """motion_rest with each hand replaced by hand_rest's, placed at the motion's own wrist."""
    rest = motion_rest.copy()
    for wrist, first in ((20, 22), (21, 37)):
        hand = list(range(first, first + 15))
        rest[hand] = rest[wrist] + hand_rest[hand] - hand_rest[wrist]
    return rest


def map_pose_data(sam3d_patcher, motion, body_estimate=False, fingers=True, hand_rest=None):
    """MHR_POSE_DATA for body motion by direct joint mapping, in the motion's world (y-up, metres).

    body_estimate gives the rig the motion's body_estimate (SAM3D Body's median shape and scale
    for the person) instead of the average body. With fingers off, the fingers keep the
    rig's rest pose and move rigidly with the wrist. hand_rest, SMPL-H rest joints (52, 3)
    from the body model, gives the exact rest hands; without it they are recovered from
    the motion, which is imprecise for the fingers.
    """
    comfy.model_management.load_models_gpu([sam3d_patcher])
    inner = sam3d_patcher.model
    head = inner.head_pose
    parents = extract_rig_static(sam3d_patcher)["parents"].astype(np.int64)
    if not body_estimate:
        bind = bind_skel_state(sam3d_patcher).astype(np.float64)
        shape = np.zeros(head.mhr.NUM_IDENTITY, dtype=np.float32)
        rig_floor = zero_pose_rest_verts(sam3d_patcher, shape)[:, 1].min()
    else:
        estimate = motion["body_estimate"]
        shape = estimate["shape_params"].numpy().astype(np.float32)
        scale = estimate["scale_params"].numpy().astype(np.float32)
        bind, rig_floor = _scaled_rest(head, shape, scale)
    bind_pos, bind_rot = bind[:, :3] * 0.01, _quat_to_matrix(bind[:, 3:7])

    world_rot = global_rotations(SMPLH_PARENTS, motion["rotations"].double().numpy())
    motion_joints = motion["joint_positions"].double().numpy()
    motion_rest = _motion_rest_pose(world_rot, motion_joints)
    if hand_rest is not None:
        motion_rest = _with_hand_rest(motion_rest, hand_rest)
    align = _rest_alignment(parents, bind_pos, motion_rest)
    if not fingers:
        align = {j: v for j, v in align.items() if j not in _FINGER_JOINTS}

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
