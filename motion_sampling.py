"""Flow sampling of body motion and decoding of the motion representation.

The network predicts the clean motion from a noisy one. Sampling integrates the
straight flow from Gaussian noise (t = 0) to motion (t = 1) with explicit Euler
steps, turning each clean-motion prediction into a velocity.

Motion representation, per frame and normalized by the model's stored statistics:
  root velocity on the ground plane (x, z) | root height (y) |
  joint positions relative to the ground-plane root (52 x 3) |
  local joint rotations as two matrix columns (52 x 6) | body shape (16) |
  foot contacts (4).
World axes are y-up; units are metres and seconds.
"""

import logging

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils

from .motion_network import FRAME_RATE, MAX_FRAMES

# Widths of the representation's components, in order. Model invariant: fixed by
# the trained output layout (their sum is checked against the checkpoint).
_LAYOUT = (("root_velocity", 2), ("root_height", 1), ("joint_positions", 156),
           ("rotations", 312), ("shape", 16), ("foot_contacts", 4))
JOINTS = 52


def _column_pair_to_matrix(six):
    """(..., 6) first two rotation-matrix columns (row-major 3x2) -> (..., 3, 3)."""
    pair = six.reshape(*six.shape[:-1], 3, 2)
    first = F.normalize(pair[..., 0], dim=-1)
    second = pair[..., 1]
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def relative_camera_rotation(rotation):
    """(T, 3, 3) world-to-camera rotations -> (T, 9) rotations relative to the first frame."""
    rel = rotation @ rotation[0].transpose(-1, -2)
    return rel.reshape(rotation.shape[0], 9)


def decode(model, latent):
    """(B, T, width) normalized motion -> dict of world-space motion fields (float32)."""
    stats = model.stats
    width = sum(w for _, w in _LAYOUT)
    if latent.shape[-1] != width:
        raise ValueError(f"Model outputs {latent.shape[-1]} channels; expected {width}")
    parts = dict(zip((n for n, _ in _LAYOUT), latent.float().split([w for _, w in _LAYOUT], dim=-1)))
    b, frames = latent.shape[:2]

    vel = stats.root_velocity
    velocity_xz = parts["root_velocity"] * vel.std[..., [0, 2]] + vel.mean[..., [0, 2]]
    pos = stats.root_position
    height = parts["root_height"] * pos.std[..., 1:2] + pos.mean[..., 1:2]
    joints = parts["joint_positions"].reshape(b, frames, JOINTS, 3)
    joints = joints * stats.joint_positions.std + stats.joint_positions.mean
    rot = stats.local_rotations
    six = parts["rotations"].reshape(b, frames, JOINTS, 6) * rot.std + rot.mean
    shape = (parts["shape"] * stats.shape.std + stats.shape.mean).mean(dim=1)
    contacts = parts["foot_contacts"] * stats.foot_contacts.std + stats.foot_contacts.mean

    # Ground-plane root path: integrate velocity from the origin; the first frame's velocity is unused.
    steps = torch.zeros_like(velocity_xz)
    steps[:, 1:] = velocity_xz[:, 1:] / FRAME_RATE
    planar = steps.cumsum(dim=1)
    root_path = torch.stack((planar[..., 0], height[..., 0], planar[..., 1]), dim=-1)
    offset = torch.stack((planar[..., 0], torch.zeros_like(planar[..., 0]), planar[..., 1]), dim=-1)

    return {
        "rotations": _column_pair_to_matrix(six),
        "joint_positions": joints + offset[:, :, None],
        "root_path": root_path,
        "shape": shape,
        "foot_contacts": contacts,
    }


@torch.no_grad()
def sample(patcher, body_tokens, camera_rotation, seed, steps):
    """Sample one motion. body_tokens (T, token_width); camera_rotation (T, 3, 3) world-to-camera.

    Returns the decoded fields (batch dimension removed) on the CPU.
    """
    comfy.model_management.load_models_gpu([patcher])
    model = patcher.model
    device = patcher.load_device
    frames = body_tokens.shape[0]
    if frames > MAX_FRAMES:
        logging.warning("Body motion: %d frames is longer than the %d the model was trained on; "
                        "quality may drop", frames, MAX_FRAMES)
    width = model.net.motion_in.weight.shape[1]

    tokens = body_tokens.to(device, torch.float32)[None]
    camera = relative_camera_rotation(camera_rotation.to(torch.float32)).to(device)[None]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((1, frames, width), generator=generator, dtype=torch.float32).to(device)
    times = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32, device=device)
    min_remaining = 1.0 / steps  # keeps the velocity finite at the last step

    progress = comfy.utils.ProgressBar(steps)
    for i in range(steps):
        comfy.model_management.throw_exception_if_processing_interrupted()
        t, dt = times[i], times[i + 1] - times[i]
        clean = model(x, t.expand(1), tokens, camera).float()
        x = x + dt * (clean - x) / (1.0 - t).clamp_min(min_remaining)
        progress.update(1)

    return {k: v[0].cpu() for k, v in decode(model, x).items()}
