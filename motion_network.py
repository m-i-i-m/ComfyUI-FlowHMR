"""Motion denoising network and its native ComfyUI loading.

The network maps a noisy motion sequence, a flow time and per-frame conditioning
(SAM3D Body tokens plus camera rotation) to a velocity over the motion sequence.

Layout: an input projection, two conditioning embeddings, a small conditioning
refiner, a stack of two-stream blocks (motion and conditioning keep separate
weights but attend jointly), a stack of fused single-stream blocks, and an
adaptive output head. Every size is read from the checkpoint; only the values in
the "Model invariants" section below are fixed, because they are properties of
the trained weights that no tensor shape records.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import comfy.ldm.modules.attention
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils

# ---------------------------------------------------------------- Model invariants
# Frame grid the weights were trained on, and the longest sequence seen in training.
FRAME_RATE = 30
MAX_FRAMES = 360
# Attention reach in frames. Motion frames see motion frames within MOTION_REACH and
# conditioning frames within CONDITION_REACH; conditioning frames see conditioning
# frames within CONDITION_REACH and never see motion frames.
MOTION_REACH = 60
CONDITION_REACH = 3
# Flow time is scaled before the sinusoidal embedding: by TIME_SCALE for the main
# adapter, unscaled inside the conditioning refiner.
TIME_SCALE = 1000.0
REFINER_TIME_SCALE = 1.0
# Frequency base shared by the sinusoidal time embedding and the rotary positions.
FREQUENCY_BASE = 10000.0
# Normalization epsilons per site.
BLOCK_NORM_EPS = 1e-6
HEAD_NORM_EPS = 1e-5
REFINER_NORM_EPS = 1e-5
# Compute dtypes the weights tolerate (trained in float32; float16 is not offered).
SUPPORTED_DTYPES = [torch.bfloat16, torch.float32]

STAT_COMPONENTS = (
    "root_velocity", "root_position", "joint_positions",
    "global_rotations", "local_rotations", "shape", "foot_contacts",
)


# ---------------------------------------------------------------- shared math
def _layer_norm(x, eps):
    """Parameter-free layer norm computed in float32."""
    return F.layer_norm(x.float(), (x.shape[-1],), eps=eps)


def _affine_norm(module, x):
    """Apply a comfy.ops LayerNorm/RMSNorm in float32 whatever the stored weight dtype."""
    x = x.float()
    shape = module.normalized_shape
    with comfy.ops.CastBiasWeightContext(module, x, offloadable=True) as (weight, bias):
        if isinstance(module, nn.RMSNorm):
            return F.rms_norm(x, shape, weight, module.eps)
        return F.layer_norm(x, shape, weight, bias, module.eps)


def _modulate(x_f32, shift, scale):
    return x_f32 * (1.0 + scale.float()) + shift.float()


def _sinusoid(t, width, scale):
    """Cos/sin embedding of a (B,) time vector into (B, width), float32."""
    half = width // 2
    freqs = torch.exp(-math.log(FREQUENCY_BASE) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    angles = (t.float() * scale)[:, None] * freqs[None]
    emb = torch.cat([angles.cos(), angles.sin()], dim=-1)
    if width % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _rotary_tables(length, head_width, device):
    """cos/sin tables (1, length, 1, head_width) for interleaved-pair rotary positions."""
    pair = torch.arange(head_width // 2, dtype=torch.float32, device=device)
    inv_freq = FREQUENCY_BASE ** (-2.0 * pair / head_width)
    angles = torch.arange(length, dtype=torch.float32, device=device)[:, None] * inv_freq[None]
    cos = angles.cos().repeat_interleave(2, dim=-1)
    sin = angles.sin().repeat_interleave(2, dim=-1)
    return cos[None, :, None, :], sin[None, :, None, :]


def _rotate(x, tables):
    """Rotate adjacent channel pairs of (B, L, H, D) by position; computed in float32."""
    cos, sin = tables
    xf = x.float()
    even, odd = xf[..., 0::2], xf[..., 1::2]
    swapped = torch.stack((-odd, even), dim=-1).flatten(-2)
    return (xf * cos + swapped * sin).to(x.dtype)


def _attend(q, k, v, mask):
    """Joint attention over (B, L, H, D) inputs; returns (B, L, H*D)."""
    heads = q.shape[2]
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    return comfy.ldm.modules.attention.optimized_attention_masked(q, k, v, heads, mask=mask, skip_reshape=True)


def _additive(visible, dtype):
    """Boolean visibility -> additive mask; rows with no visible key become fully visible."""
    visible = visible | ~visible.any(dim=-1, keepdim=True)
    return torch.zeros(visible.shape, dtype=dtype, device=visible.device).masked_fill(~visible, float("-inf"))


def joint_attention_mask(motion_valid, cond_valid, dtype):
    """(B, 1, M+C, M+C) additive mask for the two-stream and fused blocks."""
    m, c = motion_valid.shape[1], cond_valid.shape[1]
    device = motion_valid.device
    mi = torch.arange(m, device=device)
    ci = torch.arange(c, device=device)
    mm = (mi[:, None] - mi[None, :]).abs() <= MOTION_REACH
    mc = (mi[:, None] - ci[None, :]).abs() <= CONDITION_REACH
    cm = torch.zeros((c, m), dtype=torch.bool, device=device)
    cc = (ci[:, None] - ci[None, :]).abs() <= CONDITION_REACH
    band = torch.cat([torch.cat([mm, mc], 1), torch.cat([cm, cc], 1)], 0)
    keys = torch.cat([motion_valid, cond_valid], 1)
    visible = band[None] & keys[:, None, :]
    return _additive(visible, dtype)[:, None]


def refiner_attention_mask(valid, dtype):
    """(B, 1, L, L) additive mask among valid tokens; isolated rows attend to themselves."""
    pair = valid[:, :, None] & valid[:, None, :]
    lonely = ~pair.any(dim=-1, keepdim=True)
    diag = torch.eye(valid.shape[1], dtype=torch.bool, device=valid.device)[None]
    pair = torch.where(lonely, diag, pair)
    return _additive(pair, dtype)[:, None]


# ---------------------------------------------------------------- modules
class TwoLayerMLP(nn.Module):
    def __init__(self, width_in, hidden, width_out, activation, ops, dtype, device):
        super().__init__()
        self.fc_in = ops.Linear(width_in, hidden, dtype=dtype, device=device)
        self.fc_out = ops.Linear(hidden, width_out, dtype=dtype, device=device)
        self.activation = activation

    def forward(self, x):
        return self.fc_out(self.activation(self.fc_in(x)))


def _gelu_tanh(x):
    return F.gelu(x, approximate="tanh")


class QKNormAttention(nn.Module):
    """qkv projection, per-head q/k normalization and output projection."""

    def __init__(self, width, head_width, norm, ops, dtype, device):
        super().__init__()
        self.heads = width // head_width
        self.qkv = ops.Linear(width, 3 * width, dtype=dtype, device=device)
        self.q_norm = norm(head_width)
        self.k_norm = norm(head_width)
        self.out = ops.Linear(width, width, dtype=dtype, device=device)

    def project(self, x, tables=None):
        b, length, _ = x.shape
        q, k, v = self.qkv(x).view(b, length, 3, self.heads, -1).unbind(2)
        q = _affine_norm(self.q_norm, q).to(v.dtype)
        k = _affine_norm(self.k_norm, k).to(v.dtype)
        if tables is not None:
            q, k = _rotate(q, tables), _rotate(k, tables)
        return q, k, v


class JointStream(nn.Module):
    """One stream of a two-stream block: modulation, attention parts and MLP."""

    def __init__(self, width, head_width, hidden, ops, dtype, device):
        super().__init__()
        self.modulation = ops.Linear(width, 6 * width, dtype=dtype, device=device)
        rms = lambda n: ops.RMSNorm(n, eps=BLOCK_NORM_EPS, elementwise_affine=True, dtype=torch.float32, device=device)
        self.attn = QKNormAttention(width, head_width, rms, ops, dtype, device)
        self.mlp = TwoLayerMLP(width, hidden, width, _gelu_tanh, ops, dtype, device)


class JointBlock(nn.Module):
    def __init__(self, width, head_width, hidden, ops, dtype, device):
        super().__init__()
        self.motion = JointStream(width, head_width, hidden, ops, dtype, device)
        self.cond = JointStream(width, head_width, hidden, ops, dtype, device)

    def forward(self, motion, cond, adapter, motion_tables, cond_tables, mask):
        act = F.silu(adapter)
        mod_m = self.motion.modulation(act).chunk(6, dim=-1)
        mod_c = self.cond.modulation(act).chunk(6, dim=-1)
        dt = motion.dtype
        qm, km, vm = self.motion.attn.project(_modulate(_layer_norm(motion, BLOCK_NORM_EPS), mod_m[0], mod_m[1]).to(dt), motion_tables)
        qc, kc, vc = self.cond.attn.project(_modulate(_layer_norm(cond, BLOCK_NORM_EPS), mod_c[0], mod_c[1]).to(dt), cond_tables)
        out = _attend(torch.cat((qm, qc), 1), torch.cat((km, kc), 1), torch.cat((vm, vc), 1), mask)
        out_m, out_c = out[:, :motion.shape[1]], out[:, motion.shape[1]:]
        motion = motion + self.motion.attn.out(out_m) * mod_m[2]
        motion = motion + self.motion.mlp(_modulate(_layer_norm(motion, BLOCK_NORM_EPS), mod_m[3], mod_m[4]).to(dt)) * mod_m[5]
        cond = cond + self.cond.attn.out(out_c) * mod_c[2]
        cond = cond + self.cond.mlp(_modulate(_layer_norm(cond, BLOCK_NORM_EPS), mod_c[3], mod_c[4]).to(dt)) * mod_c[5]
        return motion, cond


class FusedBlock(nn.Module):
    """Single-stream block: one projection yields qkv and the MLP hidden state."""

    def __init__(self, width, head_width, hidden, ops, dtype, device):
        super().__init__()
        self.width, self.hidden, self.heads = width, hidden, width // head_width
        self.modulation = ops.Linear(width, 3 * width, dtype=dtype, device=device)
        self.proj_in = ops.Linear(width, 3 * width + hidden, dtype=dtype, device=device)
        self.proj_out = ops.Linear(width + hidden, width, dtype=dtype, device=device)
        self.q_norm = ops.RMSNorm(head_width, eps=BLOCK_NORM_EPS, elementwise_affine=True, dtype=torch.float32, device=device)
        self.k_norm = ops.RMSNorm(head_width, eps=BLOCK_NORM_EPS, elementwise_affine=True, dtype=torch.float32, device=device)

    def forward(self, x, motion_length, adapter, motion_tables, cond_tables, mask):
        shift, scale, gate = self.modulation(F.silu(adapter)).chunk(3, dim=-1)
        h = _modulate(_layer_norm(x, BLOCK_NORM_EPS), shift, scale).to(x.dtype)
        qkv, mlp_hidden = self.proj_in(h).split([3 * self.width, self.hidden], dim=-1)
        b, length, _ = qkv.shape
        q, k, v = qkv.view(b, length, 3, self.heads, -1).unbind(2)
        q = _affine_norm(self.q_norm, q).to(v.dtype)
        k = _affine_norm(self.k_norm, k).to(v.dtype)
        q = torch.cat((_rotate(q[:, :motion_length], motion_tables), _rotate(q[:, motion_length:], cond_tables)), 1)
        k = torch.cat((_rotate(k[:, :motion_length], motion_tables), _rotate(k[:, motion_length:], cond_tables)), 1)
        out = _attend(q, k, v, mask)
        return x + self.proj_out(torch.cat((out, _gelu_tanh(mlp_hidden)), dim=-1)) * gate


class RefinerBlock(nn.Module):
    def __init__(self, width, head_width, hidden, ops, dtype, device):
        super().__init__()
        ln = lambda n: ops.LayerNorm(n, eps=REFINER_NORM_EPS, elementwise_affine=True, dtype=torch.float32, device=device)
        self.norm_attn = ln(width)
        self.norm_mlp = ln(width)
        self.modulation = ops.Linear(width, 2 * width, dtype=dtype, device=device)
        self.attn = QKNormAttention(width, head_width, ln, ops, dtype, device)
        self.mlp = TwoLayerMLP(width, hidden, width, F.silu, ops, dtype, device)

    def forward(self, x, context, mask, dt):
        gate_attn, gate_mlp = self.modulation(F.silu(context)).chunk(2, dim=-1)
        q, k, v = self.attn.project(_affine_norm(self.norm_attn, x).to(dt))
        x = x.float() + self.attn.out(_attend(q, k, v, mask)).float() * gate_attn.float()
        return x + self.mlp(_affine_norm(self.norm_mlp, x).to(dt)).float() * gate_mlp.float()


class ConditionRefiner(nn.Module):
    """Refines per-frame conditioning tokens before the joint blocks (float32 stream)."""

    def __init__(self, width, head_width, hidden, depth, ops, dtype, device):
        super().__init__()
        self.proj_in = ops.Linear(width, width, dtype=dtype, device=device)
        self.time_embed = TwoLayerMLP(width, width, width, F.silu, ops, dtype, device)
        self.context_embed = TwoLayerMLP(width, width, width, F.silu, ops, dtype, device)
        self.blocks = nn.ModuleList(RefinerBlock(width, head_width, hidden, ops, dtype, device) for _ in range(depth))

    def forward(self, tokens, t, valid, dt):
        width = tokens.shape[-1]
        time_vec = self.time_embed(_sinusoid(t, width, REFINER_TIME_SCALE).to(dt))[:, None]
        weights = valid[..., None].to(tokens.dtype)
        pooled = (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)  # count of valid frames; 0 -> no division by zero
        context = time_vec + self.context_embed(pooled.to(dt))[:, None]
        mask = None if bool(valid.all()) else refiner_attention_mask(valid, dt)
        x = self.proj_in(tokens.to(dt))
        for block in self.blocks:
            x = block(x, context, mask, dt)
        return x


class OutputHead(nn.Module):
    def __init__(self, width, out_width, ops, dtype, device):
        super().__init__()
        self.modulation = ops.Linear(width, 2 * width, dtype=dtype, device=device)
        self.proj = ops.Linear(width, out_width, dtype=dtype, device=device)

    def forward(self, x, adapter):
        shift, scale = self.modulation(F.silu(adapter)).chunk(2, dim=-1)
        return self.proj(_modulate(_layer_norm(x, HEAD_NORM_EPS), shift, scale).to(x.dtype))


class ConditionEmbed(nn.Module):
    def __init__(self, width, camera_width, token_width, ops, dtype, device):
        super().__init__()
        self.camera_rotation = ops.Linear(camera_width, width, dtype=dtype, device=device)
        self.body_tokens = ops.Linear(token_width, width, dtype=dtype, device=device)


class DenoiseNetwork(nn.Module):
    def __init__(self, dims, ops, dtype, device):
        super().__init__()
        w, hw, hidden = dims["width"], dims["head_width"], dims["hidden"]
        self.pooled_width = dims["pooled_width"]
        self.motion_in = ops.Linear(dims["motion_width"], w, dtype=dtype, device=device)
        self.cond_embed = ConditionEmbed(w, dims["camera_width"], dims["token_width"], ops, dtype, device)
        self.time_embed = TwoLayerMLP(w, w, w, F.silu, ops, dtype, device)
        self.pooled_embed = TwoLayerMLP(self.pooled_width, w, w, F.silu, ops, dtype, device)
        self.cond_refiner = ConditionRefiner(w, hw, dims["refiner_hidden"], dims["refiner_depth"], ops, dtype, device)
        self.joint_blocks = nn.ModuleList(JointBlock(w, hw, hidden, ops, dtype, device) for _ in range(dims["joint_depth"]))
        self.fused_blocks = nn.ModuleList(FusedBlock(w, hw, hidden, ops, dtype, device) for _ in range(dims["fused_depth"]))
        self.head = OutputHead(w, dims["motion_width"], ops, dtype, device)

    def forward(self, motion, t, body_tokens, camera_rotation, frame_valid, dt):
        b, frames, _ = motion.shape
        width = self.motion_in.weight.shape[0]
        x = self.motion_in(motion.to(dt))
        adapter = self.time_embed(_sinusoid(t, width, TIME_SCALE).to(dt))[:, None]
        # The pooled-vector input is unused by this model and fed as zeros, as in training.
        adapter = adapter + self.pooled_embed(torch.zeros((b, 1, self.pooled_width), dtype=dt, device=x.device))
        cond = self.cond_embed.camera_rotation(camera_rotation.to(dt)) + self.cond_embed.body_tokens(body_tokens.to(dt))
        cond = self.cond_refiner(cond, t, frame_valid, dt).to(dt)
        mask = joint_attention_mask(frame_valid, frame_valid, dt)
        head_width = self.joint_blocks[0].motion.attn.q_norm.weight.shape[0]
        motion_tables = _rotary_tables(frames, head_width, x.device)
        cond_tables = _rotary_tables(cond.shape[1], head_width, x.device)
        for block in self.joint_blocks:
            x, cond = block(x, cond, adapter, motion_tables, cond_tables, mask)
        h = torch.cat((x, cond), 1)
        for block in self.fused_blocks:
            h = block(h, frames, adapter, motion_tables, cond_tables, mask)
        return self.head(h[:, :frames], adapter)


class StatPair(nn.Module):
    def __init__(self, shape, device):
        super().__init__()
        self.register_buffer("mean", torch.empty(shape, device=device))
        self.register_buffer("std", torch.empty(shape, device=device))


class MotionStats(nn.Module):
    """Per-component normalization statistics of the motion representation."""

    def __init__(self, shapes, device):
        super().__init__()
        for name in STAT_COMPONENTS:
            self.add_module(name, StatPair(shapes[name], device))


class BodyMotionModel(nn.Module):
    def __init__(self, dims, stat_shapes, compute_dtype, ops, weight_dtype, device=None):
        super().__init__()
        self.compute_dtype = compute_dtype
        self.net = DenoiseNetwork(dims, ops, weight_dtype, device)
        self.stats = MotionStats(stat_shapes, device)

    def forward(self, motion, t, body_tokens, camera_rotation, frame_valid=None):
        """Velocity (B, T, motion_width) for noisy motion at flow time t (B,)."""
        if frame_valid is None:
            frame_valid = torch.ones(motion.shape[:2], dtype=torch.bool, device=motion.device)
        return self.net(motion, t, body_tokens, camera_rotation, frame_valid, self.compute_dtype)


# ---------------------------------------------------------------- loading
def _count(sd, prefix):
    pattern = prefix + "{}."
    n = 0
    while any(k.startswith(pattern.format(n)) for k in sd):
        n += 1
    return n


def detect_dims(sd):
    """Architecture sizes read from tensor shapes and key presence."""
    try:
        motion_in = sd["net.motion_in.weight"]
        dims = {
            "width": motion_in.shape[0],
            "motion_width": motion_in.shape[1],
            "camera_width": sd["net.cond_embed.camera_rotation.weight"].shape[1],
            "token_width": sd["net.cond_embed.body_tokens.weight"].shape[1],
            "pooled_width": sd["net.pooled_embed.fc_in.weight"].shape[1],
            "head_width": sd["net.joint_blocks.0.motion.attn.q_norm.weight"].shape[0],
            "hidden": sd["net.joint_blocks.0.motion.mlp.fc_in.weight"].shape[0],
            "refiner_hidden": sd["net.cond_refiner.blocks.0.mlp.fc_in.weight"].shape[0],
        }
    except KeyError as missing:
        raise ValueError(f"Not a body motion checkpoint: missing tensor {missing}") from None
    dims["joint_depth"] = _count(sd, "net.joint_blocks.")
    dims["fused_depth"] = _count(sd, "net.fused_blocks.")
    dims["refiner_depth"] = _count(sd, "net.cond_refiner.blocks.")
    if dims["width"] % dims["head_width"]:
        raise ValueError("Checkpoint width is not a multiple of its attention head width")
    return dims


def load_body_motion(sd):
    """Build the model on the meta device, attach the file-backed weights and wrap it in a patcher."""
    dims = detect_dims(sd)
    stat_shapes = {name: sd[f"stats.{name}.mean"].shape for name in STAT_COMPONENTS}
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    net_weights = {k: v for k, v in sd.items() if k.startswith("net.")}
    file_dtype = comfy.utils.weight_dtype(net_weights)
    compute_dtype = comfy.model_management.unet_dtype(
        device=load_device, model_params=-1, supported_dtypes=SUPPORTED_DTYPES, weight_dtype=file_dtype)
    manual_cast = None if compute_dtype == file_dtype else compute_dtype
    ops = comfy.ops.pick_operations(file_dtype, manual_cast, load_device=load_device)
    model = BodyMotionModel(dims, stat_shapes, compute_dtype, ops, file_dtype, device="meta")
    model.load_state_dict(sd, strict=True, assign=True)
    model.train(False)
    return comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=load_device,
        offload_device=offload_device,
        size=comfy.model_management.module_size(model),
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
