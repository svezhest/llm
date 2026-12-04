# Qwen4-35B-A3B: first run through the worker (2026-12-04)

Model: `Qwen/Qwen4-35B-A3B` as the MLX conversion `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`
(mixed 3 / 5 / 6 / 8-bit), with the n-gram embedding table left on SSD
(`weights/qwen4-35b-a3b-oq3e-ssd`, built by mlx-vlm's `prepare_external_ple_model`).
Stack: mlx-vlm 0.8.3, mlx 0.32.5, the worker of branch `qwen4`. Text only (`QWEN_TEXT_ONLY=1`),
`QWEN_WIRED_LIMIT_GB=22`, `QWEN_PREFILL_STEP=512`, no drafter, thinking at the template's default.

**This is a smoke run, not a benchmark.** The machine was in use (browsers open, 19 GiB of
application memory, swap grew from 4.5 to 7.1 GB during the run), every configuration is a separate
process, and nothing is interleaved. The speeds below are orders of magnitude, not measurements in
the sense of [measuring.md](../../measuring.md). The correctness results (equal / not equal texts)
do not depend on that.

Raw data: [raw/qwen4_first_run/](raw/qwen4_first_run/) (the worker's log lines per run, the short
requests, the library reference script). The long prompts are the first 13,000 / 45,000 characters
of `docs/scheduler.md + drafters.md + prompt-cache.md + prefill.md` plus one question (3,871 and
14,442 prompt tokens).

## What works

| check | result |
|---|---|
| load | 8 s; resident 16.8 GB (text only, table on SSD) |
| plain path (bf16, every fast path off) vs the library's `stream_generate`, temperature 0 | the same 400 tokens, character for character |
| the same request twice | the same text |
| kernel self-tests at load (`QWEN_FP16=1`) | pfqmm on for 365 modules (5 / 6 / 8-bit g64); GDN in-projections fused in 30 layers; fused SDPA on |
| fp16 cast with the table on SSD | on (`rows of 1 lookup tables on SSD too`) |
| prompt cache, shared 14K-token prefix | HIT 14,112 of 14,448 tokens, first token after 1.2 s (cold: 62–96 s); the answer equals the cold one |
| two rows at once | run, 22–24 + 25–27 tok/s per row |

## What does not match

- **Two rows are not equal to the solo answers.** Both rows of a pair diverge from their solo text
  after 40–200 tokens (the continuation stays sensible). `QWEN_BATCH_INVARIANT=1` is refused at load
  for this checkpoint (mixed widths, MoE experts, fused GDN are "not row-exact at any B"). Whether
  the difference is the batched-decode numerics class (near-ties) or a defect in the new row code is
  **not verified**: it needs a teacher-forced comparison of logits (top-1 agreement, KL), not built.
  On the CPU with the tiny model the rows equal solo.
- **fp16 vs bf16.** The fp16 answer leaves the bf16 one after ~25 tokens. bf16 logits have a step of
  0.125–0.25 at their magnitude, so near-ties are everywhere; which of the two is closer to a
  full-precision model is not measured.
- **A conversation's second turn misses the cache** (54-token first turn): the first turn's entry
  ends where the next prompt has no slab end, and reply KV is not built for this model. A turn hits
  the checkpoint of the turn before the previous one at best.

## Speed (indicative)

| configuration | prompt | first token | prefill tok/s | decode tok/s | peak |
|---|---|---|---|---|---|
| plain (bf16, kernels off) | 54 (first request) | 8.1 s | — | 26.5 | 16.9 GB |
| plain | 54 (warm) | 0.6 s | — | 30–32 | 16.9 GB |
| plain | 3,871 | 28.9 s | 134 | 26.4 | 18.0 GB |
| plain | 14,442 | 73.5 s | 196 | 25.0 | 18.3 GB |
| fp16 + kernels | 54 (warm) | 0.26 s | — | 29–32 | 16.9 GB |
| fp16 + kernels | 3,871 | 25.1 s | 154 | 27.3 | 18.0 GB |
| fp16 + kernels | 14,442 (3 runs) | 62 / 78 / 96 s | 231 / 185 / 150 | 18–26 | 18.3 GB |
| the library alone (bf16, 2048-token chunks, vision loaded) | 14,442 | 72 s | 200 | 25–28 | 20.2 GB |
| fp16 + kernels, prompt cache, 14K prefix held | 14,448, 14,112 cached | 1.2 s | — | 26.7 | 19.0 GB |

Readings:

- The worker is at the library's speed, not above it. The kernels that carry the Qwen3.x models
  (pfqmm in prefill, the fused GDN in decode) passed their self-tests and changed little: the time
  is somewhere else. Not profiled yet. Candidates: the MoE on `QuantizedSwitchLinear` (3-bit
  experts, no kernel of ours), the 8192-wide gated-residual mixers, the n-gram rows read from SSD
  with a host sync on every forward (16 rows per token), the sparse-attention indexer.
- Against the Qwen3.6-35B-A3B on the same machine ([models.md](../../models.md): decode 65–68 tok/s,
  8K prefill in 13–15 s) this is 2–2.5× slower in decode and ~3× slower in prefill.
- Decode does not slow down between 54 and 14K tokens of context within this noise (the masked
  dense attention and the indexer work above the 2,048-token budget are not visible).
- Memory: the KV is small (23,720 B/token with the indexer state at fp16: 0.33 GB at 14K), so a
  quantized KV saves little here and was not tried.

## Found on the way

- The chat template uses transformers' `{% generation %}` tag; the engine's template scan parsed it
  with plain jinja2 and the worker died at load. Fixed (`engine.py`, a no-op extension for the scan).
- The worker's default `presence_penalty` is 1.5 (the Qwen3.x setting); the model's
  `generation_config.json` has none (temperature 1.0, top-k 20, top-p 0.95). A comparison with the
  library needs `presence_penalty: 0` in the request; whether 1.5 is right for Qwen4 is open.

## Not done

Profile of prefill and decode; the logits comparison for B = 2; fp16 vs bf16 quality; context above
14K (the cap was 32K); vision; drafters (the built-in MTP head, the third-party DFlash2 drafter:
parked); `reasoning_effort` mapping to the template's `xhigh / high / low / off`; reply KV, MOVE,
the disk tier and quantized-KV stores for the indexed cache; the 9B / 27B A/B on the new library
stack (needed before the bump can go to `main`).
