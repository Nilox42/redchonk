#!/usr/bin/env python3
"""Makes the draft model's file for RedChonk from what Red Hat published (RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2 on Hugging Face).

  tools/draft_model.py FOLDER OUT.gguf    FOLDER has config.json and model.safetensors

Matrices become Q4_0, the selector's two tables Q8_0, the rest F32. Needs numpy. OUT must have "dflash" in its name and lie beside the model to be found.
"""
import json, struct, sys
import numpy as np

LAYER = {"input_layernorm.weight": "attn_norm.weight", "attention_conv.kernel_projection.weight": "attn_conv_proj.weight", "attention_conv.base_kernel": "attn_conv_base",
         "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
         "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
         "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight", "mlp_conv.base_kernel": "ffn_conv_base", "mlp.gate_proj.weight": "ffn_gate.weight",
         "mlp.up_proj.weight": "ffn_up.weight", "mlp.down_proj.weight": "ffn_down.weight"}
OTHER = {"fc.weight": "fc.weight", "hidden_norm.weight": "enc.output_norm.weight", "norm.weight": "output_norm.weight",
         "candidate_selector.hidden_projection.weight": "selector_hidden.weight", "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
         "candidate_selector.successor_codebook": "selector_successor.weight"}
F32, Q4_0, Q8_0 = 0, 2, 8
ALIGN = 32


def name(n):
    if n in OTHER: return OTHER[n]
    _, i, rest = n.split(".", 2)
    return f"blk.{i}.{LAYER[rest]}"


def load(path):
    """name -> (shape, values as f32), of BF16 or F32 tensors."""
    raw = np.memmap(path, np.uint8, "r")
    n = int(raw[:8].view("<u8")[0])
    out = {}
    for k, t in json.loads(bytes(raw[8:8 + n])).items():
        if k == "__metadata__": continue
        a, b = (8 + n + x for x in t["data_offsets"])
        v = raw[a:b].copy()
        if t["dtype"] == "BF16": v = (v.view("<u2").astype("<u4") << 16).view("<f4")
        elif t["dtype"] == "F32": v = v.view("<f4")
        else: sys.exit(f"{k}: {t['dtype']} was not expected")
        out[k] = (t["shape"], v)
    return out


def blocks(x, scale):
    """Blocks of 32: their scales and the values divided by them."""
    x = x.reshape(-1, 32)
    d = scale(x)
    return d.astype("<f2").view("u1").reshape(-1, 2), x * np.where(d != 0, np.float32(1) / np.where(d == 0, 1, d), 0).astype("f4")[:, None]


def q4(x):
    d, y = blocks(x, lambda x: x[np.arange(len(x)), np.abs(x).argmax(1)] / -8)
    q = np.minimum(15, (y + np.float32(8.5)).astype("i1")).astype("u1")
    return np.concatenate([d, q[:, :16] | q[:, 16:] << 4], 1).tobytes()


def q8(x):
    d, y = blocks(x, lambda x: np.abs(x).max(1) / np.float32(127))
    return np.concatenate([d, (np.sign(y) * np.floor(np.abs(y) + np.float32(0.5))).astype("i1").view("u1")], 1).tobytes()


def main(folder, out):
    c = json.load(open(folder + "/config.json"))
    d = c["transformer_layer_config"]
    layers = d["num_hidden_layers"]
    if not (d["layer_types"] == ["sliding_attention"] * layers and c["sliding_window_non_causal"] and c["sample_from_anchor"] and d["hidden_act"] == "silu" and not c.get("no_rope_layers")):
        sys.exit("this draft model is built in another way")
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    i32, f32, string = (lambda v: struct.pack("<Ii", 5, v)), (lambda v: struct.pack("<If", 6, v)), (lambda v: struct.pack("<I", 8) + text(v))
    ints = lambda v: struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
    meta = {"general.architecture": string("dflash"), "general.name": string("NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2 by Red Hat"),
            "dflash.embedding_length": i32(d["hidden_size"]), "dflash.block_count": i32(layers), "dflash.feed_forward_length": i32(d["intermediate_size"]),
            "dflash.attention.head_count": i32(d["num_attention_heads"]), "dflash.attention.head_count_kv": i32(d["num_key_value_heads"]),
            "dflash.attention.key_length": i32(d["head_dim"]), "dflash.attention.layer_norm_rms_epsilon": f32(d["rms_norm_eps"]),
            "dflash.rope.freq_base": f32(d["rope_parameters"]["rope_theta"]), "dflash.rope.dimension_count": i32(d["head_dim"]),
            "dflash.attention.sliding_window": i32(d["sliding_window"]), "dflash.attention.rope_pattern": ints([1] * layers), "dflash.block_size": i32(c["block_size"]),
            "dflash.conv_kernel_size": i32(c["conv_kernel_size"]), "dflash.conv_group_size": i32(c["conv_group_size"]), "dflash.selector_rank": i32(c["selector_rank"]),
            "dflash.selector_top_k": i32(32), "dflash.selector_unary_soft_cap": f32(c["selector_unary_soft_cap"]), "dflash.target_layers": ints(c["aux_hidden_state_layer_ids"]),
            "tokenizer.ggml.mask_token_id": i32(c["mask_token_id"])}
    tensors, at = [], 0
    for n, (shape, v) in sorted(load(folder + "/model.safetensors").items()):
        kind = F32 if len(shape) != 2 else Q8_0 if "codebook" in n else Q4_0
        b = {F32: lambda v: v.tobytes(), Q4_0: q4, Q8_0: q8}[kind](v)
        tensors.append((name(n), kind, shape[::-1], at, b))
        at += (len(b) + ALIGN - 1) // ALIGN * ALIGN
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(text(k) + v for k, v in meta.items())
    for n, kind, shape, at, _ in tensors: head += text(n) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, at)
    with open(out, "wb") as f:
        for b in [head] + [t[4] for t in tensors]: f.write(b + bytes(-len(b) % ALIGN))
    print(f"{out}: {len(tensors)} tensors")


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(*sys.argv[1:])
