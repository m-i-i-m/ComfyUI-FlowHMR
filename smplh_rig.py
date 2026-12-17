"""SMPL-H body model as an external rig for ComfyUI's native pose-file export.

The native "Create 3D Animation File" node accepts pose data from rigs other than
MHR when the payload carries ``_skeleton_override``: parents, bind pose, skin and
rest mesh. Per frame it reads each joint's global rotation and position (y-up,
metres) and the root offset ``pred_cam_t`` (camera axes, y and z negated), which it
applies only when its ``camera_translation`` option is on.

SMPL-H conventions: joint rotations are axis-angle, local to the parent; the rest
pose has every joint unrotated; ``trans`` moves the whole body, so the pelvis sits
at its rest position plus ``trans``.
"""

import numpy as np

from .motion_network import FRAME_RATE

_MAX_INFLUENCES = 8  # skin influences per vertex the native exporter accepts
# SMPL-H kinematic tree (52 joints): body 0-21, left hand 22-36, right hand 37-51; each hand
# lists index, middle, pinky, ring, thumb, three joints each.
SMPLH_PARENTS = np.array(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
    + [p for wrist, first in ((20, 22), (21, 37)) for f in range(5) for p in (wrist, first + 3 * f, first + 3 * f + 1)]
)


def global_rotations(parents, rotations):
    """World rotations (T, J, 3, 3) from local joint rotations (T, J, 3, 3)."""
    out = np.empty_like(rotations)
    for j, p in enumerate(parents):  # parents precede children
        out[:, j] = rotations[:, j] if p < 0 else out[:, p] @ rotations[:, j]
    return out


def load_body_model(path):
    """SMPL-H model arrays from a ``.npz`` model file (no pickled objects)."""
    with np.load(path, allow_pickle=False) as data:
        model = {k: data[k] for k in ("v_template", "shapedirs", "J_regressor", "kintree_table", "weights", "f")}
    joints = model["J_regressor"].shape[0]
    if joints != len(SMPLH_PARENTS):
        raise ValueError(f"body model has {joints} joints; an SMPL-H model has {len(SMPLH_PARENTS)} "
                         "(SMPL and SMPL-X models are not supported)")
    parents = model["kintree_table"][0].astype(np.int64)
    parents[(parents < 0) | (parents >= joints)] = -1
    model["parents"] = parents
    return model


def load_motion(path):
    """Axis-angle poses (T, J, 3), trans (T, 3), betas (B,) and frame rate from a motion ``.npz``."""
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in ("poses", "trans") if k not in data.files]
        if missing:
            raise ValueError(f"motion file lacks {', '.join(missing)}")
        poses = data["poses"].astype(np.float64)
        trans = data["trans"].astype(np.float64).reshape(-1, 3)
        betas = data["betas"].astype(np.float64).reshape(-1) if "betas" in data.files else np.zeros(0)
        rate_key = next((k for k in ("mocap_framerate", "mocap_frame_rate", "fps") if k in data.files), None)
        fps = float(data[rate_key]) if rate_key else float(FRAME_RATE)
    poses = poses.reshape(poses.shape[0], -1, 3)
    if poses.shape[0] != trans.shape[0]:
        raise ValueError(f"motion file has {poses.shape[0]} poses but {trans.shape[0]} translations")
    return poses, trans, betas, fps


def axis_angle_to_matrix(v):
    """Rodrigues: (..., 3) axis-angle to (..., 3, 3)."""
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = v / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(v.shape[:-1] + (3, 3))
    s, c = np.sin(angle)[..., None], np.cos(angle)[..., None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def rest_shape(model, betas):
    """Rest-pose vertices (V, 3) and joints (J, 3) for a body shape, y-up metres."""
    dirs = model["shapedirs"]
    b = np.zeros(dirs.shape[-1])
    n = min(len(betas), len(b))
    b[:n] = betas[:n]
    verts = model["v_template"] + dirs @ b
    return verts, model["J_regressor"] @ verts


def forward_kinematics(parents, rest_joints, rotations):
    """Global rotations (T, J, 3, 3) and joint positions (T, J, 3) from local rotations, root at rest."""
    rot = global_rotations(parents, rotations)
    pos = np.empty(rotations.shape[:2] + (3,))
    for j, p in enumerate(parents):  # parents precede children
        pos[:, j] = rest_joints[j] if p < 0 else pos[:, p] + rot[:, p] @ (rest_joints[j] - rest_joints[p])
    return rot, pos


def _compact_skin(weights):
    """Top influences per vertex: joint ids (V, 8) uint16, renormalized weights (V, 8), max count."""
    order = np.argsort(-weights, axis=1)[:, :_MAX_INFLUENCES]
    top = np.take_along_axis(weights, order, axis=1)
    top = top / np.maximum(top.sum(1, keepdims=True), 1e-12)
    used = int((top > 0).sum(1).max())
    return order.astype(np.uint16), top.astype(np.float32), used


def trans_from_pelvis(model, betas, pelvis):
    """SMPL-H ``trans`` (T, 3) that puts the pelvis on a given world path (T, 3)."""
    return pelvis - rest_shape(model, betas)[1][0]


def pose_data(model, rotations, trans, betas):
    """Native external-rig pose data (one track) from local joint rotations (T, J, 3, 3)."""
    parents = model["parents"]
    joints = len(parents)
    if rotations.shape[1] < joints:
        raise ValueError(f"motion has {rotations.shape[1]} joints; the body model has {joints}")
    verts, rest_joints = rest_shape(model, betas)
    rot, pos = forward_kinematics(parents, rest_joints, rotations[:, :joints].astype(np.float64))
    root_offset = trans * np.array([1.0, -1.0, -1.0])  # the exporter negates y and z back

    skin_joints, skin_weights, influences = _compact_skin(model["weights"])
    bind = np.zeros((joints, 8), np.float32)
    bind[:, :3] = rest_joints
    bind[:, 6:8] = 1.0  # identity quaternion (x y z w), unit scale
    faces = model["f"].astype(np.uint32)
    frames = [[{"pred_global_rots": rot[t].astype(np.float32),
                "pred_joint_coords": pos[t].astype(np.float32),
                "pred_cam_t": root_offset[t].astype(np.float32)}] for t in range(len(rotations))]
    return {
        "frames": frames,
        "faces": faces,
        "_skeleton_override": {
            "parents": parents.astype(np.int32),
            "bind_global_m": bind,
            "lbs_compact_joints": skin_joints,
            "lbs_compact_weights": skin_weights,
            "lbs_compact_max_inf": influences,
            "rest_verts_m": verts.astype(np.float32),
            "faces": faces,
            "per_frame_y_down": False,
        },
    }
