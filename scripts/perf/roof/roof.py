"""Hardware roofs for the two stand models on an M1 Max (32-core GPU, 32 GB).

Pure Python (no MLX, no GPU). Reads the model dirs' `config.json` and the
safetensors headers, and prints every roof number of
docs/perf/2026-11-29/roofs.md:

* decode: the bytes a step must read -- the language model's weights once
  (all but the embedding table, which is a gather of one row), every row's KV,
  every row's GDN state read and written (as `_step_bytes` in
  src/worker/qwen_worker/sched_admit.py) -- over a bandwidth: ms per step and
  tok/s. With B rows also the FLOP floor (2 x linear params x B + attention)
  over a FLOP rate; the roof is the larger of the two times.
* prefill: FLOPs per prompt token as a function of the prompt length S: the
  linears (2 x params, no lm_head: prefill slabs compute no logits), the
  full-attention layers' causal QK^T + PV (4 H D per key, sum over positions),
  the GDN recurrence (a fixed term per token, an estimate); over a FLOP rate.
* a fit of measured cold prefill times to t(S) = a S + b S^2 (least squares on
  the relative error), the share of b S^2 at each S and the rates a and b imply.
* the measured numbers the report quotes, each with its source file, and the
  share of the roof they reach.

Constants (all overridable):
  --bw-nominal 400 (GB/s)  Apple's figure for the M1 Max's unified memory
                           (LPDDR5-6400, 512-bit bus). Nominal: no kernel here
                           has been measured above 361 GB/s.
  --bw-measured 352 (GB/s) the best stream our kernels reach: the 4-bit lm_head's
                           1-row qmv, 352 GB/s (the 6-bit head 349), measured in
                           docs/perf/2026-11-15/design/oq4e_speed.md. For scale:
                           the 1 GiB fp16 sum probe reads 334-339 GB/s in every
                           bench session (docs/perf/2026-11-17/decode_27b_bench.md,
                           docs/perf/2026-11-18/decode_9b_bench.md), copy 344-361.
  --flops-nominal 10.4 (TFLOPS) the commonly quoted M1 Max 32-core fp32 figure.
                           Apple's GPUs of this generation issue fp16 FMAs at
                           the fp32 rate, so it is used as the fp16 roof too;
                           an estimate, not an Apple fp16 specification
                           (docs/perf/2026-10-12/prefill_profile.md uses it the
                           same way).
  --flops-gemm 9.5 (TFLOPS) MLX's own fp16 GEMM on the 9B's prefill shapes, the
                           best dense rate measured on this GPU
                           (docs/perf/2026-10-12/prefill_profile.md, gemm_bench).

Usage (from the repo root):
  python3 scripts/perf/roof/roof.py                 # all sections, markdown
  python3 scripts/perf/roof/roof.py --json out.json # also the numbers as JSON
If a weights dir is missing, the weight bytes fall back to the sizes stated in
docs/models.md (marked "docs" in the output) and the shapes to the built-in
copies of the two configs' dimensions.
"""
import argparse
import glob
import json
import os
import struct
import sys

GB = 1e9
GIB = 2 ** 30
KV_START = 5000          # quantized_kv_start: KV stays fp16 below it (docs/models.md)
GROUP = 64               # affine group size of every quantized tensor here
# GDN recurrence FLOPs per token, per value head, in units of Dk * Dv: decay
# (1), k^T S (2), the rank-1 update (2) and its add (1), q^T S (2). An estimate
# of the arithmetic, not of the kernel (which is latency-bound in prefill).
GDN_FLOP_UNITS = 8

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _find_weights():
    """`weights/` of this checkout, else of the first parent dir that has one
    (a git worktree under .claude/worktrees/ shares the main checkout's
    git-ignored weights); ROOF_WEIGHTS overrides."""
    if os.environ.get("ROOF_WEIGHTS"):
        return os.environ["ROOF_WEIGHTS"]
    d = REPO
    while True:
        w = os.path.join(d, "weights")
        if os.path.isdir(os.path.join(w, "ornith15-9b-mlx-8bit")) or \
                os.path.isdir(os.path.join(w, "qwen38-27b-mlx-oq4e")):
            return w
        up = os.path.dirname(d)
        if up == d:
            return os.path.join(REPO, "weights")
        d = up


WEIGHTS = _find_weights()

# Built-in copies of the dimensions (used only when a config.json is missing).
FALLBACK_TC = {
    "ornith15-9b-mlx-8bit": dict(
        hidden_size=4096, intermediate_size=12288, num_hidden_layers=32,
        full_attention_interval=4, num_attention_heads=16, num_key_value_heads=4,
        head_dim=256, attn_output_gate=True, linear_num_key_heads=16,
        linear_num_value_heads=32, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, vocab_size=248320),
    "qwen38-27b-mlx-oq4e": dict(
        hidden_size=5120, intermediate_size=17408, num_hidden_layers=64,
        full_attention_interval=4, num_attention_heads=24, num_key_value_heads=4,
        head_dim=256, attn_output_gate=True, linear_num_key_heads=16,
        linear_num_value_heads=48, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, vocab_size=248320),
}
FALLBACK_TC["qwen38-27b-mlx-4bit"] = FALLBACK_TC["qwen38-27b-mlx-oq4e"]
# docs/models.md, used only when the safetensors headers cannot be read:
# 9B "~9.5 GB on disk = 9.5 GB loaded" (embedding included); 27B oQ4e
# "LM ~14.85 GiB" (MTP excluded, embedding included).
FALLBACK_LM_BYTES = {"ornith15-9b-mlx-8bit": 9.5 * GB,
                     "qwen38-27b-mlx-oq4e": 14.85 * GIB,
                     "qwen38-27b-mlx-4bit": 14.09 * GIB}

MODELS = {
    # key: (dir, KV bits on the stand, label)
    "9b": ("ornith15-9b-mlx-8bit", 0, "Ornith-1.5 9B, MLX 8-bit, fp16 KV"),
    "27b": ("qwen38-27b-mlx-oq4e", 8, "Qwen3.8 27B, oQ4e (mixed 4-8 bit), q8 KV"),
    # the checkpoint docs/perf/2026-11-16/profile_27b.md and verify_att2.md profiled
    "27b-u4": ("qwen38-27b-mlx-4bit", 0, "Qwen3.8 27B, uniform 4-bit, fp16 KV"),
}


# --------------------------------------------------------------------------
# Model description
# --------------------------------------------------------------------------

class Model:
    def __init__(self, key, weights_dir=WEIGHTS):
        self.key = key
        self.dirname, self.kv_bits, self.label = MODELS[key]
        self.path = os.path.join(weights_dir, self.dirname)
        cfg_path = os.path.join(self.path, "config.json")
        self.source = "config.json + safetensors headers"
        if os.path.isfile(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
            self.tc = cfg.get("text_config", cfg)
            self.quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
        else:
            self.tc = dict(FALLBACK_TC[self.dirname])
            self.quant = {"bits": 8 if key == "9b" else 4, "group_size": GROUP}
            if key == "27b":     # docs/models.md: lm_head 6, embed 5
                self.quant["language_model.lm_head"] = {"bits": 6}
                self.quant["language_model.model.embed_tokens"] = {"bits": 5}
            self.source = "built-in dims (weights dir not readable)"
        self.header = read_headers(self.path)
        if not self.header:
            self.source = "built-in dims + docs/models.md sizes (weights dir not readable)"

    # ---- shapes -------------------------------------------------------------
    @property
    def layer_types(self):
        t = self.tc.get("layer_types")
        if t:
            return list(t)
        n, k = self.tc["num_hidden_layers"], self.tc["full_attention_interval"]
        return ["full_attention" if (i + 1) % k == 0 else "linear_attention"
                for i in range(n)]

    @property
    def n_fa(self):
        return sum(1 for t in self.layer_types if t == "full_attention")

    @property
    def n_gdn(self):
        return sum(1 for t in self.layer_types if t == "linear_attention")

    def linear_modules(self, head=True):
        """(quantization key, n_in, n_out) of every linear the language model
        runs per token; the lm_head last when `head`."""
        tc = self.tc
        h, inter = tc["hidden_size"], tc["intermediate_size"]
        nq, nkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
        nk, nv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        dk, dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        qmul = 2 if tc.get("attn_output_gate", False) else 1
        out = []
        for i, t in enumerate(self.layer_types):
            p = f"language_model.model.layers.{i}."
            if t == "full_attention":
                out += [(p + "self_attn.q_proj", h, nq * hd * qmul),
                        (p + "self_attn.k_proj", h, nkv * hd),
                        (p + "self_attn.v_proj", h, nkv * hd),
                        (p + "self_attn.o_proj", nq * hd, h)]
            else:
                out += [(p + "linear_attn.in_proj_qkv", h, 2 * nk * dk + nv * dv),
                        (p + "linear_attn.in_proj_z", h, nv * dv),
                        (p + "linear_attn.in_proj_b", h, nv),
                        (p + "linear_attn.in_proj_a", h, nv),
                        (p + "linear_attn.out_proj", nv * dv, h)]
            out += [(p + "mlp.gate_proj", h, inter), (p + "mlp.up_proj", h, inter),
                    (p + "mlp.down_proj", inter, h)]
        if head:
            out.append(("language_model.lm_head", h, tc["vocab_size"]))
        return out

    def bits(self, key):
        o = self.quant.get(key)
        if isinstance(o, dict):
            return o["bits"]
        return self.quant.get("bits", 16)

    def linear_params(self, head=True):
        return sum(i * o for _, i, o in self.linear_modules(head))

    def linear_bytes_from_config(self, head=True):
        """Weights + fp16 scale and bias per group of 64, per the config's bits."""
        return sum(qbytes(i, o, self.bits(k)) for k, i, o in self.linear_modules(head))

    # ---- bytes from the headers --------------------------------------------
    def header_split(self):
        """Bytes by role, from the safetensors headers: `step` = what a decode
        step reads (language model without embedding, MTP head, vision tower),
        `embed`, `mtp`, `vision`, `head` (lm_head, also inside `step`)."""
        s = dict(step=0, embed=0, mtp=0, vision=0, head=0, total=0)
        for name, b in self.header.items():
            s["total"] += b
            if name.startswith("vision_tower") or ".visual." in name or name.startswith("visual"):
                s["vision"] += b
            elif ".mtp." in name or name.startswith("mtp."):
                s["mtp"] += b
            elif "embed_tokens" in name:
                s["embed"] += b
            else:
                s["step"] += b
                if "lm_head" in name:
                    s["head"] += b
        return s

    def weight_step_bytes(self):
        """Weight bytes one decode step reads, and where the figure comes from."""
        if self.header:
            return self.header_split()["step"], "safetensors headers"
        tc = self.tc
        embed = qbytes(tc["hidden_size"], tc["vocab_size"],
                       self.bits("language_model.model.embed_tokens"))
        return FALLBACK_LM_BYTES[self.dirname] - embed, "docs/models.md minus the embedding (estimate)"

    # ---- state per token / per row -----------------------------------------
    def kv_token_bytes(self, bits):
        """Full-attention KV bytes per token of one row (sizing._kv_token_bytes)."""
        elems = 2 * self.n_fa * self.tc["num_key_value_heads"] * self.tc["head_dim"]
        return elems * 2 if not bits else int(elems * (bits / 8 + 4 / 64))

    def gdn_row_bytes(self):
        """Recurrent state of one row: conv state (fp16) + delta-rule state
        (fp32) (sizing._gdn_row_bytes)."""
        tc = self.tc
        nk, nv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        dk, dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        conv_dim = 2 * nk * dk + nv * dv
        per = (tc["linear_conv_kernel_dim"] - 1) * conv_dim * 2 + nv * dv * dk * 4
        return self.n_gdn * per

    def kv_bytes(self, ctx):
        """KV bytes a row at `ctx` tokens holds (whole cache quantized past
        KV_START when the model runs quantized KV, as `_step_bytes` counts it)."""
        bits = self.kv_bits if (self.kv_bits and ctx >= KV_START) else 0
        return ctx * self.kv_token_bytes(bits)

    # ---- FLOPs --------------------------------------------------------------
    def attn_flops_per_key(self):
        """QK^T + PV for one query against one key, summed over FA layers."""
        return 4 * self.tc["num_attention_heads"] * self.tc["head_dim"] * self.n_fa

    def gdn_flops_per_token(self):
        tc = self.tc
        nk, nv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        dk, dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        conv = 2 * tc["linear_conv_kernel_dim"] * (2 * nk * dk + nv * dv)
        return self.n_gdn * (GDN_FLOP_UNITS * nv * dk * dv + conv)


def qbytes(n_in, n_out, bits, group=GROUP):
    if bits >= 16:
        return n_in * n_out * 2
    return n_in * n_out * bits // 8 + 2 * (n_in * n_out // group) * 2


def read_headers(path):
    """{tensor name: bytes} from every *.safetensors file's JSON header."""
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        try:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
        except OSError:
            return {}
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = v["data_offsets"][1] - v["data_offsets"][0]
    return out


# --------------------------------------------------------------------------
# Roofs
# --------------------------------------------------------------------------

def decode_roof(m, ctxs, bw, rate):
    """One decode step over rows at contexts `ctxs`: bytes, FLOPs, the
    bandwidth time, the FLOP time, the roof (the larger) in ms, tok/s."""
    w, _ = m.weight_step_bytes()
    kv = sum(m.kv_bytes(c) for c in ctxs)
    gdn = 2 * len(ctxs) * m.gdn_row_bytes()
    byt = w + kv + gdn
    flops = 2 * len(ctxs) * m.linear_params(head=True) + sum(m.attn_flops_per_key() * c for c in ctxs)
    t_bw, t_fl = byt / bw, flops / rate
    t = max(t_bw, t_fl)
    return dict(bytes=byt, w=w, kv=kv, gdn=gdn, flops=flops, ms_bw=t_bw * 1e3,
                ms_fl=t_fl * 1e3, ms=t * 1e3, tok_s=len(ctxs) / t)


def prefill_flops(m, S):
    """FLOPs of a cold prefill of S tokens: (linear, attention, gdn)."""
    lin = 2 * m.linear_params(head=False) * S
    att = m.attn_flops_per_key() * S * (S + 1) / 2
    gdn = m.gdn_flops_per_token() * S
    return lin, att, gdn


def fit_ab(points):
    """Least squares of t = a S + b S^2 on the relative error (weights 1/t^2).
    Returns a, b and the relative residuals."""
    s11 = s12 = s22 = r1 = r2 = 0.0
    for S, t in points:
        x1, x2 = S / t, S * S / t
        s11 += x1 * x1
        s12 += x1 * x2
        s22 += x2 * x2
        r1 += x1
        r2 += x2
    det = s11 * s22 - s12 * s12
    a = (r1 * s22 - r2 * s12) / det
    b = (s11 * r2 - s12 * r1) / det
    res = [(S, t, a * S + b * S * S, (a * S + b * S * S) / t - 1) for S, t in points]
    return a, b, res


# --------------------------------------------------------------------------
# Measured inputs (quoted, not re-measured). Contexts: prompt + half the
# generated tokens (the mean context of a 256-token answer).
# --------------------------------------------------------------------------

B9 = "docs/perf/2026-11-18/decode_9b_bench.md"
B9RAW = "docs/perf/2026-11-18/raw/bench9"
B27 = "docs/perf/2026-11-17/decode_27b_bench.md"
B27RAW = "docs/perf/2026-11-17/raw/bench27"
P27 = "docs/perf/2026-11-16/profile_27b.md"
OQ = "docs/perf/2026-11-15/design/oq4e_speed.md"
VQ8 = "docs/perf/2026-11-16/vatt_q8.md"
VA2 = "docs/perf/2026-11-16/verify_att2.md"
MRQ = "docs/perf/2026-10-12/mrqmm.md"
BUMP = "docs/perf/2026-10-12/bump/speed/decode_summary.txt"
RAT = "docs/perf/2026-10-16/rattn_microbench.md"
PFP = "docs/perf/2026-10-12/prefill_profile.md"

MEASURED = {
    # plain decode, one row: (prompt tokens, tok/s, note, source)
    "decode_9b": [
        (2048, 37.5, "greedy, class medians 37.5 (cells 37.3-37.5)", B9),
        (2048, 36.3, "sampled T 0.6 / top-p / top-k", B9),
        (8192, 36.45, "code 36.4 / Russian 36.5, round 1", B9),
        (32768, 32.35, "code 32.8 / Russian 31.9, round 1", B9),
        (81919, 28.1, "code, round 1", B9),
    ],
    "decode_27b": [
        (2048, 18.95, "greedy, first cells of both sessions (cool machine): 18.9-19.0", B27),
        (2048, 15.65, "greedy, cells 13-19 (warm machine): 15.6-15.9", B27),
        (2048, 18.5, "decode_probe, in-process A B A B", OQ),
        (2048, 1e3 / 58.61, "step_prof B = 1 period 58.61 ms", OQ),
        (32768, 11.89, "stand config + DFlash loaded, plain runs, in-process; no short-context "
                       "reference in that process", VQ8),
        (78016, 11.97, "next turn of a 78K conversation, 20-21-token answers; the same process "
                       "read 12.95 tok/s on a short prompt", VQ8),
    ],
    # the uniform 4-bit 27B, fp16 KV (the profiled checkpoint)
    "decode_27b-u4": [
        (2048, 1e3 / 51.3, "GPU time of the step (decode_classes base 51.3 ms)", P27),
        (2048, 1e3 / 50.4, "plain requests in spec_prof, 50.0-50.4 ms/token", P27),
        (32768, 1e3 / 74.3, "GPU time of the step, MLX decode SDPA (before vatt)", P27),
        (32768, 1e3 / 65.9, "plain requests in spec_prof (15.2 tok/s)", P27),
        (32768, 16.53, "QWEN_DECODE_ATT (vatt), in-process A/B; MLX SDPA 14.87", VA2),
        (61440, 14.37, "QWEN_DECODE_ATT (vatt), in-process A/B; MLX SDPA 10.61", VA2),
    ],
    # decode attention, one layer, one query: (model, keys, ms, kernel, source)
    "att_layer": [
        ("9b", 2048, 0.139, "MLX sdpa_vector (the 9B's path)", VA2),
        ("9b", 8192, 0.181, "MLX sdpa_vector", VA2),
        ("9b", 32768, 0.486, "MLX sdpa_vector", VA2),
        ("9b", 61440, 0.830, "MLX sdpa_vector", VA2),
        ("27b-u4", 32768, 1.20, "MLX sdpa_vector, fp16 (27B layout, G = 6)", P27),
        ("27b-u4", 61440, 2.81, "MLX sdpa_vector, fp16", P27),
        ("27b-u4", 61440, 0.91, "vatt fp16", VA2),
        ("27b-u4", 32768, 0.564, "vatt fp16", VQ8),
        ("27b-u4", 81920, 1.178, "vatt fp16", VQ8),
        ("27b", 8192, 0.199, "vatt q8 (the stand's path)", VQ8),
        ("27b", 32768, 0.463, "vatt q8", VQ8),
        ("27b", 61440, 0.753, "vatt q8", VQ8),
        ("27b", 81920, 0.910, "vatt q8", VQ8),
        ("27b", 131072, 1.576, "vatt q8", VQ8),
        ("27b", 32768, 1.725, "library q8 SDPA (before vatt q8)", VQ8),
    ],
    # 9B batched steps: (B, context per row, ms per step, note, source)
    "batch_9b": [
        (1, 1024, 27.1, "step_ab, mrqmm on", MRQ),
        (8, 1024, 34.1, "step_ab, mrqmm on", MRQ),
        (16, 1024, 51.8, "step_ab, mrqmm on", MRQ),
        (1, 1024, 26.6, "bump A/B, 3 rounds 26.63-26.66", BUMP),
        (8, 1024, 34.5, "bump A/B round 1 (rounds 2-3: 41.7-41.8)", BUMP),
        (8, 1024, 41.7, "bump A/B rounds 2-3 (quoted in models.md)", BUMP),
        (16, 1024, 52.6, "bump A/B round 1 (rounds 2-3: 61.4)", BUMP),
        (16, 1024, 61.4, "bump A/B rounds 2-3 (quoted in models.md)", BUMP),
        (8, 12288, 65.8, "uniform 12K, base", RAT),
        (8, 20480, 72.2, "uniform 20K, base", RAT),
        (8, 30720, 85.4, "uniform 30K, base", RAT),
    ],
    "batch_27b-u4": [
        (3, 700, 80.2, "step_prof A/B, mrqmm 4-bit, ~600-token prompts", P27),
        (8, 700, 103.2, "step_prof A/B, mrqmm 4-bit", P27),
        (16, 700, 166.8, "step_prof A/B, mrqmm 4-bit", P27),
    ],
    # cold prefill, worker-side time to first token: (S, seconds, note, source)
    "prefill_9b_bench": [
        (2048, 3.50, "median of the 18 cold 2K cells of the two day sessions (3.49-3.71)", B9RAW),
        (8192, 13.97, "code", B9RAW),
        (8191, 13.91, "Russian", B9RAW),
        (32768, 65.92, "code", B9RAW),
        (32768, 70.66, "Russian", B9RAW),
        (81919, 218.29, "code", B9RAW),
    ],
    "prefill_9b_inproc": [
        (8192, 14.1, "pfqmm + slab 2048, round 1", PFP),
        (8192, 14.7, "round 2", PFP),
        (32768, 71.3, "round 1", PFP),
        (32768, 76.6, "round 2", PFP),
        (65536, 165.2, "final code", PFP),
        (122880, 390.9, "final code", PFP),
    ],
    "prefill_27b": [
        (2047, 12.38, "plain, first cold cell (cool machine)", B27RAW),
        (8192, 51.16, "`auto` (drafters' prompt work included), code", B27RAW),
        (32768, 279.76, "`auto`, code", B27RAW),
    ],
    # extra 27B cold prefills, for comparison with the fit only
    "prefill_27b_check": [
        (2048, 15.6, "plain, warm cells 13-19 (15.5-15.7)", B27RAW),
        (8191, 52.72, "`auto`, Russian", B27RAW),
        (32768, 287.84, "`auto`, Russian", B27RAW),
        (32768, 295.5, "DFlash stand config, fp16 KV, in-process", VQ8),
        (32768, 311.8, "DFlash stand config, q8 KV, in-process", VQ8),
        (32836, 281.5, "stand long_ctx, DFlash", OQ),
        (60068, 567.8, "stand long_ctx, DFlash", OQ),
        (78037, 924.5, "stand, fp16 KV, DFlash", VQ8),
        (78036, 968.5, "stand, q8 KV, DFlash", VQ8),
    ],
}


def bench_prefill_points(raw_dir, system, plan):
    """Worker-side cold TTFTs (s) by prompt tokens from the bench sessions'
    JSON (`server_stats.worker_requests`, cached == 0, more than 100 tokens).
    Returns {prompt_tokens: [seconds, ...]} or {} when the raw dir is missing."""
    out = {}
    for f in sorted(glob.glob(os.path.join(REPO, raw_dir, f"*{system}-{plan}-r0", "session.json"))):
        with open(f) as fh:
            d = json.load(fh)
        reqs = d.get("server_stats", {}).get("worker_requests", [])
        res = [r for r in d.get("results", []) if r.get("kind") != "warmup"]
        for r, w in zip(res, reqs[1:]):
            if w.get("cached") == 0 and r.get("prompt_tokens", 0) > 100:
                out.setdefault(r["prompt_tokens"], []).append(w["ttft_ms"] / 1e3)
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def f(x, n=1):
    return f"{x:.{n}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bw-nominal", type=float, default=400.0, help="GB/s")
    ap.add_argument("--bw-measured", type=float, default=352.0, help="GB/s")
    ap.add_argument("--flops-nominal", type=float, default=10.4, help="TFLOPS")
    ap.add_argument("--flops-gemm", type=float, default=9.5, help="TFLOPS")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--json", help="write the computed numbers here")
    a = ap.parse_args(argv)
    bwn, bwm = a.bw_nominal * GB, a.bw_measured * GB
    frn, frg = a.flops_nominal * 1e12, a.flops_gemm * 1e12
    out = {"constants": dict(bw_nominal=a.bw_nominal, bw_measured=a.bw_measured,
                             flops_nominal=a.flops_nominal, flops_gemm=a.flops_gemm)}
    p = print
    ms = {k: Model(k, a.weights) for k in MODELS}

    # ---- 1. inventory ---------------------------------------------------------
    p("## 1. Models\n")
    p("| | 9B (stand) | 27B oQ4e (stand) | 27B uniform 4-bit (profiled) |\n|---|---:|---:|---:|")
    rows = {}
    for k, m in ms.items():
        w, wsrc = m.weight_step_bytes()
        hs = m.header_split() if m.header else {}
        rows[k] = dict(
            source=m.source,
            layers=f"{len(m.layer_types)} ({m.n_fa} full attention, {m.n_gdn} GDN)",
            params_lin=m.linear_params(head=False), params_head=m.linear_params(True) - m.linear_params(False),
            cfg_bytes=m.linear_bytes_from_config(head=True),
            step_bytes=w, step_src=wsrc, head_bytes=hs.get("head", 0),
            embed=hs.get("embed", 0), mtp=hs.get("mtp", 0), vision=hs.get("vision", 0),
            total=hs.get("total", 0),
            kv16=m.kv_token_bytes(0), kvq=m.kv_token_bytes(m.kv_bits) if m.kv_bits else None,
            gdn_row=m.gdn_row_bytes(), lin_flop=2 * m.linear_params(head=False),
            att_flop_key=m.attn_flops_per_key(), gdn_flop=m.gdn_flops_per_token())
    r9, r27, ru4 = rows["9b"], rows["27b"], rows["27b-u4"]

    def line(name, fn):
        p(f"| {name} | {fn(r9)} | {fn(r27)} | {fn(ru4)} |")
    line("source", lambda r: r["source"])
    line("layers", lambda r: r["layers"])
    line("linear params, layers (B)", lambda r: f(r["params_lin"] / 1e9, 3))
    line("lm_head params (B)", lambda r: f(r["params_head"] / 1e9, 3))
    line("safetensors total (GiB)", lambda r: f(r["total"] / GIB, 3))
    line("  embedding / MTP / vision (GiB)", lambda r: f"{f(r['embed']/GIB,3)} / {f(r['mtp']/GIB,3)} / {f(r['vision']/GIB,3)}")
    line("**weights a decode step reads (GB)**", lambda r: f"**{f(r['step_bytes']/GB, 3)}**")
    line("  of which lm_head (GB)", lambda r: f"{f(r['head_bytes']/GB,3)} ({f(100*r['head_bytes']/r['step_bytes'])} %)")
    line("linears + head from the config's bits (GB, check)", lambda r: f(r["cfg_bytes"] / GB, 3))
    line("KV per token, fp16 (KiB)", lambda r: f(r["kv16"] / 1024, 2))
    line("KV per token, as run (KiB; q8 past 5000 tokens)", lambda r: f((r["kvq"] or r["kv16"]) / 1024, 2))
    line("GDN state per row (MiB; read + written each step)", lambda r: f(r["gdn_row"] / 2**20, 2))
    line("prefill linear FLOPs per token (G)", lambda r: f(r["lin_flop"] / 1e9, 2))
    line("attention FLOPs per (query, key) pair (K)", lambda r: f(r["att_flop_key"] / 1e3, 1))
    line("GDN recurrence FLOPs per token (G, estimate)", lambda r: f(r["gdn_flop"] / 1e9, 3))
    out["models"] = rows
    p("")

    # ---- 2. plain decode, one row, vs context ---------------------------------
    p("## 2. Plain decode, one row: roof vs measured\n")
    p("Context = prompt + 128 (the middle of a 256-token answer). Roof = bytes / bandwidth.\n")
    p("| model | prompt | bytes/token (GB): weights + KV + GDN | roof @nominal ms (tok/s) "
      "| roof @measured ms (tok/s) | measured tok/s (ms) | share of nominal / measured roof | note | source |")
    p("|---|---:|---|---:|---:|---:|---:|---|---|")
    out["decode"] = []
    for k in ("9b", "27b", "27b-u4"):
        m = ms[k]
        for S, tps, note, src in MEASURED[f"decode_{k}"]:
            ctx = S + 128
            rn, rm = decode_roof(m, [ctx], bwn, frn), decode_roof(m, [ctx], bwm, frn)
            p(f"| {k} | {S} | {f(rn['bytes']/GB,3)} = {f(rn['w']/GB,3)} + {f(rn['kv']/GB,3)} + {f(rn['gdn']/GB,3)} "
              f"| {f(rn['ms'],1)} ({f(rn['tok_s'],1)}) | {f(rm['ms'],1)} ({f(rm['tok_s'],1)}) "
              f"| {f(tps,2)} ({f(1e3/tps,1)}) | {f(100*tps/rn['tok_s'],0)} % / {f(100*tps/rm['tok_s'],0)} % | {note} | {src} |")
            out["decode"].append(dict(model=k, prompt=S, measured_tok_s=tps, roof_nominal=rn, roof_measured=rm, note=note, source=src))
    p("")
    p("Roof only (no measurement), plain decode, one row:\n")
    p("| model | prompt | KV read (GB) | roof @nominal ms (tok/s) | roof @measured ms (tok/s) | KV share of the bytes |")
    p("|---|---:|---:|---:|---:|---:|")
    out["decode_roof_ctx"] = []
    for k in ("9b", "27b"):
        for S in (2048, 8192, 32768, 61440, 81920, 131072):
            ctx = S + 128
            rn, rm = decode_roof(ms[k], [ctx], bwn, frn), decode_roof(ms[k], [ctx], bwm, frn)
            p(f"| {k} | {S} | {f(rn['kv']/GB,3)} | {f(rn['ms'],1)} ({f(rn['tok_s'],1)}) | {f(rm['ms'],1)} ({f(rm['tok_s'],1)}) | {f(100*rn['kv']/rn['bytes'],1)} % |")
            out["decode_roof_ctx"].append(dict(model=k, prompt=S, nominal=rn, measured=rm))
    p("")

    # 9B: measured step growth vs KV bytes
    p("9B, growth of the measured step over the 2K step vs the KV bytes added:\n")
    p("| prompt | measured ms | +ms over 2K | +KV GB over 2K | +ms the roof adds @measured BW | rate the extra ms imply (GB/s) |")
    p("|---:|---:|---:|---:|---:|---:|")
    m = ms["9b"]
    base = MEASURED["decode_9b"][0]
    base_ms = 1e3 / base[1]
    base_kv = m.kv_bytes(base[0] + 128)
    out["growth_9b"] = []
    for S, tps, note, src in MEASURED["decode_9b"][2:]:
        dms = 1e3 / tps - base_ms
        dkv = m.kv_bytes(S + 128) - base_kv
        p(f"| {S} | {f(1e3/tps,2)} | {f(dms,2)} | {f(dkv/GB,3)} | {f(dkv/bwm*1e3,2)} | {f(dkv/(dms/1e3)/GB,0)} |")
        out["growth_9b"].append(dict(prompt=S, dms=dms, dkv=dkv))
    p("")
    p("Decode attention, one layer, one query: KV bytes of the layer / kernel time:\n")
    p("| model | keys | KV bytes of one layer (MB) | roof @measured (ms) | measured (ms) | GB/s | share of the measured stream rate | kernel | source |")
    p("|---|---:|---:|---:|---:|---:|---:|---|---|")
    out["att_layer"] = []
    for k, n, t, kern, src in MEASURED["att_layer"]:
        mm = ms[k]
        bits = mm.kv_bits if (mm.kv_bits and "q8" in kern) else 0
        lb = n * mm.kv_token_bytes(bits) / mm.n_fa
        p(f"| {k} | {n} | {f(lb/1e6,1)} | {f(lb/bwm*1e3,3)} | {t} | {f(lb/(t/1e3)/GB,0)} | {f(100*lb/bwm/(t/1e3),0)} % | {kern} | {src} |")
        out["att_layer"].append(dict(model=k, keys=n, ms=t, layer_bytes=lb))
    p("")

    # ---- 3. batched decode, 9B ------------------------------------------------
    p("## 3. Batched decode (9B; the profiled 27B for comparison)\n")
    p("Bandwidth roof: weights once + every row's KV + 2 x GDN state per row; FLOP roof: "
      "2 x (linear + head params) x B + attention, at the nominal and the GEMM rate.\n")
    p("| B | ctx/row | GB/step | roof BW @nominal / @measured (ms) | FLOP (G) | roof FLOP @10.4 / @9.5 (ms) "
      "| roof (ms) | roof tok/s total (per row) | measured ms | measured tok/s total (per row) | share of roof | note | source |")
    p("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    out["batch"] = []
    batch_rows = [(m, r) for r in MEASURED["batch_9b"]]
    batch_rows += [(ms["27b-u4"], r) for r in MEASURED["batch_27b-u4"]]
    for mb, (B, ctx, msr, note, src) in batch_rows:
        if mb is not m and B == MEASURED["batch_27b-u4"][0][0]:
            p("| **27B uniform 4-bit, fp16 KV** | | | | | | | | | | | | |")
        rn = decode_roof(mb, [ctx] * B, bwn, frn)
        rm = decode_roof(mb, [ctx] * B, bwm, frg)
        roof = max(rm["ms_bw"], rm["ms_fl"])
        p(f"| {B} | {ctx} | {f(rn['bytes']/GB,2)} | {f(rn['ms_bw'],1)} / {f(rm['ms_bw'],1)} | {f(rn['flops']/1e9,0)} "
          f"| {f(rn['ms_fl'],1)} / {f(rm['ms_fl'],1)} | {f(roof,1)} | {f(1e3*B/roof,0)} ({f(1e3/roof,1)}) "
          f"| {f(msr,1)} | {f(1e3*B/msr,0)} ({f(1e3/msr,1)}) | {f(100*roof/msr,0)} % | {note} | {src} |")
        out["batch"].append(dict(B=B, ctx=ctx, measured_ms=msr, roof_ms=roof, nominal=rn, measured=rm, source=src))
    p("")
    p("Linears alone (mrqmm.md, op-by-op sums): 1 row qmv 30.3 ms, 8 rows 32.9, 16 rows 46.3. Their roofs:\n")
    p("| rows | weight bytes (GB) | BW roof @measured (ms) | FLOP (G) | FLOP roof @10.4 / @9.5 (ms) | measured (ms) | implied GB/s | implied TFLOPS |")
    p("|---:|---:|---:|---:|---:|---:|---:|---:|")
    lin_b = m.linear_bytes_from_config(head=True)
    for rows_, meas in ((1, 30.3), (8, 32.9), (16, 46.3)):
        fl = 2 * rows_ * m.linear_params(head=True)
        p(f"| {rows_} | {f(lin_b/GB,3)} | {f(lin_b/bwm*1e3,1)} | {f(fl/1e9,0)} | {f(fl/frn*1e3,1)} / {f(fl/frg*1e3,1)} "
          f"| {meas} | {f(lin_b/(meas/1e3)/GB,0)} | {f(fl/(meas/1e3)/1e12,2)} |")
    p("")

    # ---- 4. prefill ----------------------------------------------------------
    p("## 4. Cold prefill\n")
    p("| model | S | linear GFLOP/token | attention GFLOP/token (mean over the prompt) | GDN GFLOP/token | total | "
      "attention share of FLOPs | roof s @10.4 | roof s @9.5 |")
    p("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    out["prefill_roof"] = []
    for k in ("9b", "27b"):
        for S in (2048, 8192, 32768, 65536, 81920, 131072):
            lin, att, gdn = prefill_flops(ms[k], S)
            tot = lin + att + gdn
            p(f"| {k} | {S} | {f(lin/S/1e9,2)} | {f(att/S/1e9,2)} | {f(gdn/S/1e9,3)} | {f(tot/S/1e9,2)} "
              f"| {f(100*att/tot,1)} % | {f(tot/frn,1)} | {f(tot/frg,1)} |")
            out["prefill_roof"].append(dict(model=k, S=S, lin=lin, att=att, gdn=gdn))
    p("")
    p("Measured cold prefill vs the FLOP roof:\n")
    p("| model | S | measured s | tok/s | effective TFLOPS (all FLOPs) | share of 10.4 / of 9.5 | note | source |")
    p("|---|---:|---:|---:|---:|---:|---|---|")
    for k, key in (("9b", "prefill_9b_bench"), ("9b", "prefill_9b_inproc"), ("27b", "prefill_27b"),
                   ("27b", "prefill_27b_check")):
        for S, t, note, src in MEASURED[key]:
            lin, att, gdn = prefill_flops(ms[k], S)
            eff = (lin + att + gdn) / t
            p(f"| {k} | {S} | {f(t,2)} | {f(S/t,0)} | {f(eff/1e12,2)} | {f(100*eff/frn,0)} % / {f(100*eff/frg,0)} % | {note} | {src} |")
    p("")
    out["fits"] = {}
    for k, key in (("9b", "prefill_9b_bench"), ("9b", "prefill_9b_inproc"), ("27b", "prefill_27b")):
        mm = ms[k]
        pts = [(S, t) for S, t, _, _ in MEASURED[key]]
        A, Bq, res = fit_ab(pts)
        lin_tok = 2 * mm.linear_params(head=False) + mm.gdn_flops_per_token()
        att_coef = mm.attn_flops_per_key() / 2       # FLOPs of a prompt = att_coef * S^2 (+ O(S))
        p(f"Fit `{key}` ({k}): t(S) = a S + b S^2, a = {A*1e3:.4f} ms/token, b = {Bq*1e9:.4f} ns/token^2. "
          f"Linear term: {lin_tok/1e9:.2f} GFLOP/token / a = **{lin_tok/A/1e12:.2f} TFLOPS**; quadratic term: "
          f"{att_coef/1e3:.1f} KFLOP per token^2 / b = **{att_coef/Bq/1e12:.2f} TFLOPS** (attention).\n")
        p("| S | measured s | fit s | residual | b S^2 share of the time | attention share of the FLOPs |")
        p("|---:|---:|---:|---:|---:|---:|")
        for S, t, ft, r in res:
            lin, att, gdn = prefill_flops(mm, S)
            p(f"| {S} | {f(t,2)} | {f(ft,2)} | {f(100*r,1)} % | {f(100*Bq*S*S/ft,1)} % | {f(100*att/(lin+att+gdn),1)} % |")
        extra = []
        if k == "27b":
            for S, t, note, src in MEASURED["prefill_27b_check"]:
                ft = A * S + Bq * S * S
                extra.append(f"| {S} | {f(t,2)} | {f(ft,2)} | {f(100*(ft/t-1),1)} % | {f(100*Bq*S*S/ft,1)} % | ({note}) |")
            p("\n27B cold prefills not in the fit, against it:\n")
            p("| S | measured s | fit s | fit / measured - 1 | b S^2 share | |")
            p("|---:|---:|---:|---:|---:|---|")
            for e in extra:
                p(e)
        p("")
        out["fits"][key] = dict(a=A, b=Bq, lin_tflops=lin_tok / A / 1e12, att_tflops=att_coef / Bq / 1e12,
                                residuals=res)
        if k == "27b":
            # Sensitivity: the 8K / 32K points ran under `auto`, which on the 9B
            # costs 6-10 % of a cold prefill (decode_9b_bench.md). Remove that
            # share from those points and refit.
            p("Sensitivity (estimate): the 8K / 32K points carry `auto`'s prompt work "
              "(6-10 % of a cold prefill on the 9B, decode_9b_bench.md). Refit with it removed:\n")
            p("| `auto` share removed | a (ms/token) | linear TFLOPS | b (ns/token^2) | attention TFLOPS | b S^2 share at 32K |")
            p("|---:|---:|---:|---:|---:|---:|")
            for x in (0.0, 0.06, 0.10):
                pts2 = [(S, t / (1 + x) if S > 4096 else t) for S, t in pts]
                A2, B2, _ = fit_ab(pts2)
                S32 = 32768
                p(f"| {f(100*x,0)} % | {A2*1e3:.3f} | {f(lin_tok/A2/1e12,2)} | {B2*1e9:.1f} | {f(att_coef/B2/1e12,2)} "
                  f"| {f(100*B2*S32*S32/(A2*S32+B2*S32*S32),1)} % |")
            p("")

    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
