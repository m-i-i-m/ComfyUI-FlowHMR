"""Convert the released FlowHMR checkpoints to this pack's .safetensors weights.

The FlowHMR weights are not redistributed here. Download the original checkpoints from
https://huggingface.co/fafsaf1/flowhmr-0.46B and convert them yourself:

    flowhmr_latest/flowhmr_latest.ckpt -> body_motion.safetensors           (recommended)
    flowhmr_base/flowhmr_base.ckpt     -> body_motion_pretrain.safetensors

Usage (ComfyUI's embedded python), writing into your motion_capture model folder:
    python -I convert_weights.py <src.ckpt> <out_dir> --name body_motion [--dtype bf16] [--force]
Writes <out_dir>/<name>.safetensors, or <name>_bf16.safetensors for bf16.

Each release tensor is renamed to the pack's layout; the mapping must cover every tensor
exactly once or nothing is written, and the output is checked against the source.
Loading uses torch.load(weights_only=True). --dtype bf16 casts network weights only;
normalization statistics stay fp32.
"""

import argparse
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYOUT = "1"
NET = "net."
DTYPES = {"fp32": None, "bf16": torch.bfloat16}

# Two-layer MLPs stored as Sequential(linear, act, linear): index 0 -> fc_in, 2 -> fc_out.
_SEQ = {"0": "fc_in", "2": "fc_out"}

_STATS = {
    "smooth_root_vel": "root_velocity",
    "smooth_root_pos": "root_position",
    "local_joints_positions": "joint_positions",
    "global_rot_data": "global_rotations",
    "local_rot_data": "local_rotations",
    "rep_shapes": "shape",
    "rep_foot_contacts": "foot_contacts",
}

# (release pattern, pack replacement) for keys after the "motion_transformer." prefix.
_NET_RULES = [
    (r"input_encoder\.(weight|bias)", r"motion_in.\1"),
    (r"ctxt_encoder\.camera_R\.(weight|bias)", r"cond_embed.camera_rotation.\1"),
    (r"ctxt_encoder\.feature\.(weight|bias)", r"cond_embed.body_tokens.\1"),
    (r"timestep_encoder\.blocks\.([02])\.(weight|bias)", lambda m: f"time_embed.{_SEQ[m[1]]}.{m[2]}"),
    (r"vtxt_encoder\.linears\.([02])\.(weight|bias)", lambda m: f"pooled_embed.{_SEQ[m[1]]}.{m[2]}"),
    # conditioning refiner
    (r"text_refiner\.input_embedder\.(weight|bias)", r"cond_refiner.proj_in.\1"),
    (r"text_refiner\.timestep_encoder\.blocks\.([02])\.(weight|bias)",
     lambda m: f"cond_refiner.time_embed.{_SEQ[m[1]]}.{m[2]}"),
    (r"text_refiner\.context_encoder\.linears\.([02])\.(weight|bias)",
     lambda m: f"cond_refiner.context_embed.{_SEQ[m[1]]}.{m[2]}"),
    (r"text_refiner\.individual_token_refiner\.blocks\.(\d+)\.adaLN_modulation\.linear\.(weight|bias)",
     r"cond_refiner.blocks.\1.modulation.\2"),
    (r"text_refiner\.individual_token_refiner\.blocks\.(\d+)\.norm1\.(weight|bias)",
     r"cond_refiner.blocks.\1.norm_attn.\2"),
    (r"text_refiner\.individual_token_refiner\.blocks\.(\d+)\.norm2\.(weight|bias)",
     r"cond_refiner.blocks.\1.norm_mlp.\2"),
    (r"text_refiner\.individual_token_refiner\.blocks\.(\d+)\.self_attn_qkv\.(weight|bias)",
     r"cond_refiner.blocks.\1.attn.qkv.\2"),
    (r"text_refiner\.individual_token_refiner\.blocks\.(\d+)\.self_attn_proj\.(weight|bias)",
     r"cond_refiner.blocks.\1.attn.out.\2"),
    (r"text_refiner\.individual_token_refiner\.blocks\.(\d+)\.self_attn_([qk])_norm\.(weight|bias)",
     r"cond_refiner.blocks.\1.attn.\2_norm.\3"),
    (r"text_refiner\.individual_token_refiner\.blocks\.(\d+)\.mlp\.fc([12])\.(weight|bias)",
     lambda m: f"cond_refiner.blocks.{m[1]}.mlp.{'fc_in' if m[2] == '1' else 'fc_out'}.{m[3]}"),
    # two-stream blocks: motion stream and conditioning stream
    (r"double_blocks\.(\d+)\.(motion|text)_mod\.linear\.(weight|bias)",
     lambda m: f"joint_blocks.{m[1]}.{_stream(m[2])}.modulation.{m[3]}"),
    (r"double_blocks\.(\d+)\.(motion|text)_qkv\.(weight|bias)",
     lambda m: f"joint_blocks.{m[1]}.{_stream(m[2])}.attn.qkv.{m[3]}"),
    (r"double_blocks\.(\d+)\.(motion|text)_([qk])_norm\.weight",
     lambda m: f"joint_blocks.{m[1]}.{_stream(m[2])}.attn.{m[3]}_norm.weight"),
    (r"double_blocks\.(\d+)\.(motion|text)_out_proj\.(weight|bias)",
     lambda m: f"joint_blocks.{m[1]}.{_stream(m[2])}.attn.out.{m[3]}"),
    (r"double_blocks\.(\d+)\.(motion|text)_mlp\.fc([12])\.(weight|bias)",
     lambda m: f"joint_blocks.{m[1]}.{_stream(m[2])}.mlp.{'fc_in' if m[3] == '1' else 'fc_out'}.{m[4]}"),
    # fused single-stream blocks
    (r"single_blocks\.(\d+)\.linear1\.(weight|bias)", r"fused_blocks.\1.proj_in.\2"),
    (r"single_blocks\.(\d+)\.linear2\.(weight|bias)", r"fused_blocks.\1.proj_out.\2"),
    (r"single_blocks\.(\d+)\.modulation\.linear\.(weight|bias)", r"fused_blocks.\1.modulation.\2"),
    (r"single_blocks\.(\d+)\.([qk])_norm\.weight", r"fused_blocks.\1.\2_norm.weight"),
    # output head
    (r"final_layer\.adaLN_modulation\.linear\.(weight|bias)", r"head.modulation.\1"),
    (r"final_layer\.linear\.(weight|bias)", r"head.proj.\1"),
]
_NET_RULES = [(re.compile(p + r"\Z"), r) for p, r in _NET_RULES]


def _stream(name):
    return "motion" if name == "motion" else "cond"


def map_key(key):
    """Pack name for one release key, or None when no rule covers it."""
    if key.startswith("motion_transformer."):
        rest = key[len("motion_transformer."):]
        for pattern, repl in _NET_RULES:
            m = pattern.match(rest)
            if m:
                return NET + (repl(m) if callable(repl) else m.expand(repl))
        return None
    for release, pack in _STATS.items():
        for part in ("mean", "std"):
            if key == f"{release}_{part}":
                return f"stats.{pack}.{part}"
    return None


def rename_all(state):
    renamed, unmapped = {}, []
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise SystemExit(f"non-tensor entry in state dict: {key}")
        new = map_key(key)
        if new is None:
            unmapped.append(key)
        elif new in renamed:
            raise SystemExit(f"two keys map to {new}")
        else:
            renamed[new] = value
    if unmapped:
        raise SystemExit(f"{len(unmapped)} tensors have no mapping, e.g. {unmapped[:3]}")
    return renamed


def cast_network(tensors, dtype_name):
    target = DTYPES[dtype_name]
    if target is None:
        return tensors
    return {k: (v.to(target) if k.startswith(NET) and v.is_floating_point() else v) for k, v in tensors.items()}


def convert(src, out_dir, name, dtype_name, force):
    suffix = "" if dtype_name == "fp32" else f"_{dtype_name}"
    dst = out_dir / f"{name}{suffix}.safetensors"
    if dst.exists() and not force:
        print(f"skip {dst.name}: exists (use --force)")
        return
    ckpt = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    state = ckpt.get("model_state_dict", ckpt)
    tensors = {k: v.contiguous() for k, v in cast_network(rename_all(state), dtype_name).items()}
    meta = {"layout": LAYOUT, "dtype": dtype_name, "training_step": str(ckpt.get("global_step", ""))}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    save_file(tensors, str(tmp), metadata=meta)
    verify(tmp, state, meta, dtype_name)
    tmp.replace(dst)
    n_net = sum(k.startswith(NET) for k in tensors)
    print(f"ok   {dst.name}: {n_net} network + {len(tensors) - n_net} stats tensors, "
          f"{sum(v.numel() for v in tensors.values()):,} params, step {meta['training_step']}")


def verify(path, state, meta, dtype_name):
    """Every source tensor must reappear under its mapped name, equal after the requested cast."""
    expected = cast_network({map_key(k): v for k, v in state.items()}, dtype_name)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f.metadata() != meta:
            raise SystemExit(f"{path.name}: metadata differs")
        if set(f.keys()) != set(expected):
            raise SystemExit(f"{path.name}: key set differs")
        for k, v in expected.items():
            got = f.get_tensor(k)
            if got.dtype != v.dtype or not torch.equal(got, v):
                raise SystemExit(f"{path.name}: tensor differs: {k}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="source .ckpt")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--name", required=True, help="output stem, e.g. body_motion or body_motion_pretrain")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="fp32",
                    help="network weight dtype; stats stay fp32; bf16 adds a _bf16 suffix")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = ap.parse_args()
    if not args.src.is_file() or args.src.suffix != ".ckpt":
        raise SystemExit(f"not a .ckpt file: {args.src.name}")
    convert(args.src, args.out_dir, args.name, args.dtype, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
