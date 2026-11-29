# Hardware roofs of the two stand models on the M1 Max, and how far the measured numbers are from them

29.11.2026. A paper analysis: nothing was measured for this report. Machine: MacBook Pro M1 Max,
32-core GPU, 32 GB. Models: `weights/ornith15-9b-mlx-8bit` (the 9B: MLX 8-bit, fp16 KV) and
`weights/qwen38-27b-mlx-oq4e` (the 27B: oQ4e, mixed 4–8 bit, q8 KV past 5000 tokens). Every
measured number is quoted from a file in this repo, named next to it. Every roof is computed by
[`scripts/perf/roof/roof.py`](../../../scripts/perf/roof/roof.py) from the model dirs'
`config.json` and safetensors headers. Labels: **[M]** measured (quoted), **[R]** computed by
`roof.py`, **[E]** estimate or inference (the reasoning is given).

The argument. A decode step of one row must read every weight once, so its time is at least
(bytes read per token) / (memory bandwidth). A cold prefill computes about 2 FLOPs per weight per
token, plus attention, which grows with the context; its time is at least FLOPs / (FLOP rate). How
far a measured number sits from that floor says whether speed is still there to take.

## Summary

| mode | roof [R] | measured [M] | share of roof | what the rest is | worth pursuing? |
|---|---|---|---:|---|---|
| 9B plain decode, 1 row, 2K | 24.5 ms = 40.9 tok/s at 352 GB/s (21.5 ms = 46.5 at 400) | 37.5 tok/s greedy = 26.7 ms; 36.3 sampled ([9B bench](../2026-11-18/decode_9b_bench.md)) | 92 % (81 % of nominal) | ~2.2 ms: decode attention at 2K runs at 60 GB/s (1.1 ms for 0.07 GB); the sampler adds 0.8 ms when sampling; small kernels (not profiled on the 9B) | No. At the physics. |
| 9B plain decode, 1 row, 32K / 80K | 27.3 / 31.9 ms = 36.6 / 31.4 tok/s | 32.35 / 28.1 tok/s | 88 % / 90 % | the KV costs what its bytes cost at 240–290 GB/s; the same ~2–3 ms remainder | No (≤ 10 %). |
| 27B plain decode, 1 row, 2K | 45.0 ms = 22.2 tok/s (39.6 ms = 25.2) | 18.95 tok/s cool → 15.65 warm ([27B bench](../2026-11-17/decode_27b_bench.md)) | 85 % cool, 70 % warm | linears at 318 GB/s (~4.7 ms over the stream roof); ~4 ms of non-matmul kernels; then +11 ms as the session warms up, cause unknown | The warm-up drop: find its cause first. The linears: ≤ 9 %. |
| 27B plain decode, 1 row, 32K / 60K | 48.0 / 53.3 ms (uniform 4-bit, fp16 KV) | 16.53 / 14.37 tok/s, same checkpoint ([verify_att2](../2026-11-16/verify_att2.md)); the stand's q8 build: not measured cleanly | 79 % / 77 % | decode attention reads the KV at 238–277 GB/s (fp16 vatt); on the stand's q8 KV vatt reads at 154–196 GB/s | Some: q8 decode attention, ~4 ms at 32K and ~6.5 ms at 80K (7–10 %) [E]. |
| 9B batched decode, B = 8, 1K | 27.1 ms → 296 tok/s total | 34.1–41.7 ms → 235–192 tok/s ([mrqmm](../2026-10-12/mrqmm.md), [bump](../2026-10-12/bump/speed/decode_summary.txt)) | 79 % / 65 % | mrqmm streams 8 rows at 256 GB/s; the GDN state is 0.8 GB of the 9.5 GB a step moves | Low: prefill, not decode, sets agentic throughput. |
| 9B batched decode, B = 16, 1K | 30.2 ms (bytes) ≈ 27.0 ms (FLOPs at 9.5 TFLOPS) → 530 tok/s | 51.8–61.4 ms → 309–261 tok/s | 58 % / 49 % | the linears are MMA-bound: 46.3 ms at 5.5 TFLOPS against 26.7 ms at the GEMM rate | Only for decode-heavy throughput (up to ×1.7 in principle). |
| 9B batched decode, B = 8, 12–30K | 35.5–49.2 ms | 65.8–85.4 ms ([rattn](../2026-10-16/rattn_microbench.md)) | 54–58 % | per-row attention 25–38 % of the step; the run's non-attention step is itself 1.4× the 1K step measured elsewhere (drift) | No: a ragged kernel was measured, −3.5 % at B = 8. |
| 9B cold prefill, 2K | 2.8 s at 10.4 TFLOPS, 3.0 s at 9.5 | 3.50 s = 585 tok/s = 8.2 TFLOPS ([raw](../2026-11-18/raw/bench9)) | 79 % / 87 % | GEMMs at pfqmm's ~9.0 TFLOPS are ~90 % of the time; the GDN recurrence ~3.6 %; elementwise ~3 % | No. Within ~10 % of the best GEMM rate measured on this GPU. |
| 9B cold prefill, 80K | 152 s / 167 s | 218.3 s = 375 tok/s | 70 % / 76 % | attention is 39 % of the time, at 5.1 TFLOPS effective vs 8.5 for the linears (fit) | Some: ≤ 10 % at 80K with the fused kernel's best isolated rate, 18 % at the GEMM rate [E]. |
| 27B cold prefill, 2K | 9.7 s / 10.7 s | 12.38 s cool (15.6 warm) | 79 % / 86 % cool | as the 9B | No. |
| 27B cold prefill, 32K / 78K | 175 / 483 s at 10.4 (191 / 529 at 9.5) | 280 s (`auto`) / 925–969 s (DFlash stand) | 62 % / 50–52 % | attention at an inferred 2.4–3.1 TFLOPS, half the 9B's rate | **Yes, the largest inferred lever: 10–17 % at 32K, 18–29 % at 78K** [E]. Profile it first. |

Where there is still something to take, by size:

1. **27B long-context prefill attention** [E]: the fit puts it at 2.4–3.1 TFLOPS, half of the 9B's
   5.1. At the 9B's rate a 78K cold prefill would lose 150–270 s of 820–955 s (fitted), a 32K one
   26–48 s of 250–280 s.
   Inferred from 3 points of two kinds (plain and `auto`); a 27B prefill profile settles it.
2. **The 27B's in-session slowdown** (decode 52.8 → 63.9 ms, prefill 12.4 → 15.6 s at 2K): the
   largest measured loss on the 27B, of unknown cause. It is not in the bandwidth probe and hits
   every system tested (llama.cpp −23 %). It may be the machine and not a lever at all.
3. **9B batched decode at 16 rows**: 58 % of the roof, because mrqmm is MMA-bound at 5.5 TFLOPS. It
   pays only under a decode-heavy load. Under agentic load prefill is 81 % of the scheduler's busy
   time ([step_metric](../2026-10-24/step_metric.md)).
4. **9B long-context prefill attention**: 39 % of an 80K prefill at 5.1 TFLOPS. At most ~10 % to
   take if the head_dim-256 kernel ran at its best isolated rate (6.9 TFLOPS). Its tile variants are
   recorded dead ends ([prefill.md](../../prefill.md)).
5. **27B decode at long context on q8 KV**: vatt q8 reads at 44–56 % of the stream rate. At the
   stream rate it would save ~4 ms per token at 32K and ~6.5 ms at 80K [E].
6. **27B plain linears** at 318 GB/s against 352: ~4.7 ms (9 %) per token. Its 5-bit shapes stream
   at 262–333 GB/s in MLX's qmv ([oq4e_speed](../2026-11-15/design/oq4e_speed.md)).

Plain decode of one row (both models, 85–92 % of the stream roof while cool) and short-context
prefill (both models, 86–90 % of the GEMM rate) are at the physics. Past the decode roof the only
ways are fewer weight reads per token (speculation: `auto` ×1.33 / ×1.38 of plain on the 9B / 27B,
the same bench reports; batching) or fewer bytes per weight.

## Constants

| constant | value | what it is |
|---|---|---|
| nominal bandwidth | 400 GB/s | Apple's figure for the M1 Max's memory (LPDDR5-6400, 512-bit). No kernel here was measured above 361 GB/s. |
| measured stream rate | **352 GB/s** | the best our kernels reach: the 4-bit lm_head's 1-row qmv (6-bit: 349) [M, [oq4e_speed](../2026-11-15/design/oq4e_speed.md)]. For scale: the 1 GiB fp16 sum probe reads 334–339 GB/s in every bench session (copy 344–361) [M, both bench reports]. |
| nominal FLOP rate | 10.4 TFLOPS | the commonly quoted fp32 figure for the 32-core M1 Max. These GPUs issue fp16 FMAs at the fp32 rate, so it serves as the fp16 roof too. That is an estimate, not an Apple fp16 specification; [prefill_profile](../2026-10-12/prefill_profile.md) uses the same figure as its "fp16 peak". |
| GEMM rate | 9.5 TFLOPS | MLX's own fp16 GEMM on the 9B's prefill shapes, the best dense rate measured on this GPU [M, [prefill_profile](../2026-10-12/prefill_profile.md)]; pfqmm reaches 9.0 on the quantized shapes. |

The "measured roof" columns below use 352 GB/s and 9.5 TFLOPS; the "nominal" ones 400 GB/s and
10.4 TFLOPS.

## The models [R]

| | 9B | 27B oQ4e | 27B uniform 4-bit (the profiled checkpoint) |
|---|---:|---:|---:|
| layers | 32 (8 full attention, 24 GDN) | 64 (16 full attention, 48 GDN) | same |
| linear params in the layers / lm_head | 6.919 B / 1.017 B | 24.351 B / 1.271 B | same |
| safetensors total | 8.861 GiB | 16.314 GiB (embedding 0.814, MTP 0.301, vision 0.858) | 14.952 GiB |
| **weights a decode step reads** (all but the embedding, MTP and vision) | **8.434 GB** | **15.398 GB** | **14.418 GB** |
| of which lm_head | 1.081 GB (12.8 %) | 1.033 GB (6.7 %, 6-bit) | 0.715 GB |
| linears + head from the config's bits (check) | 8.432 GB | 15.393 GB | 14.412 GB |
| KV per token | 32 KiB (fp16) | 64 KiB fp16 below 5000 tokens, 34 KiB q8 from there | 64 KiB (fp16) |
| GDN state per row (fp32 delta state + fp16 conv state; read and written each step) | 49.1 MiB | 146.8 MiB | 146.8 MiB |
| prefill FLOPs per token, mean over a prompt of S tokens | 13.84 G + 65.5 K·S + 0.10 G | 48.70 G + 196.6 K·S + 0.31 G | |

The three terms of the last row: the linears (2 × params; prefill slabs compute no logits); the
full-attention layers' causal QK^T + PV (4·H·D per query–key pair; mean S/2 keys per query); the
GDN recurrence (~8·Hv·Dk·Dv per layer, [E], an arithmetic count of a kernel that is latency-bound
in practice). The roof's byte count is the worker's own `_step_bytes`: weights + KV + 2 × GDN
state per row. The config-derived linear bytes agree with the headers to 0.02 %, and the uniform
4-bit's 14.42 GB matches the "14.4 GB per step" of [profile_27b](../2026-11-16/profile_27b.md).

## 1. Plain decode, one row, short context (2K)

Context = prompt + 128 (the middle of a 256-token answer).

| model | bytes per token [R] | roof at 400 / 352 GB/s [R] | measured [M] | share of roof (nominal / measured) | effective rate of the whole step |
|---|---|---:|---|---:|---:|
| 9B | 8.608 GB = 8.434 weights + 0.071 KV + 0.103 GDN | 21.5 / 24.5 ms (46.5 / 40.9 tok/s) | 37.5 tok/s greedy = 26.7 ms (cells 37.3–37.5, two sessions) | 81 % / 92 % | 322 GB/s |
| 9B, sampled | same | same | 36.3 tok/s = 27.5 ms | 78 % / 89 % | |
| 27B | 15.849 GB = 15.398 + 0.143 + 0.308 | 39.6 / 45.0 ms (25.2 / 22.2) | 18.9–19.0 tok/s in the first cells (cool) | 75 % / 85 % | 300 GB/s |
| 27B | same | same | 15.6–15.9 tok/s in cells 13–19 (warm) | 62 % / 70 % | 248 GB/s |
| 27B | same | same | 18.5 tok/s ([oq4e_speed](../2026-11-15/design/oq4e_speed.md) step 5, in-process `decode_probe`); 58.61 ms = 17.1 tok/s (step 4, `step_prof`) | 73 / 83 %; 68 / 77 % | |

Sources: [decode_9b_bench.md](../2026-11-18/decode_9b_bench.md) (session cells; the 9B is flat
over a session, 0–1 %), [decode_27b_bench.md](../2026-11-17/decode_27b_bench.md) (per-cell table;
the 27B loses 16 % over a session).

**What the gap is made of.**

27B (cool: 52.8 ms measured against a 45.0 ms roof, 7.8 ms apart):

- **Linears: ~4.7 ms** [M + R]. The linears of one 1-row forward of the oQ4e take 48.39 ms in
  `oq4e_bench` ([oq4e_speed](../2026-11-15/design/oq4e_speed.md)): 15.39 GB at 318 GB/s, against
  43.7 ms at 352. The 6-bit head streams at 349 GB/s; the 5-bit modules run at 262–333 GB/s, the
  same as the 4-bit modules of the same shapes [M].
- **Everything else: ~4.4 ms** [D]: 52.8 − 48.4. On the uniform 4-bit (fp16 KV,
  [profile_27b](../2026-11-16/profile_27b.md) §1) the measured op classes of the 51.3 ms GPU step
  are: matmuls 44.6 ms (323 GB/s); full attention 0.7 ms; GDN recurrence 1.4 ms (the roof counts
  0.31 GB of GDN state read and written, 0.9 ms at 352 GB/s); small kernels 4.6–4.7 ms [M]. The
  classes come from removal variants and do not add exactly.
- **Host and pipeline: ~0** [M]. The plain step runs at its GPU time: period 51.5 ms vs 51.3 GPU,
  host wait 0.01 ms ([profile_27b](../2026-11-16/profile_27b.md) §1).
- **Sampling: +0.95 ms per token** [M, cells 1–2 of the 27B bench: 18.96 greedy vs 18.62 sampled
  on the same prompt].
- **lm_head**: inside the roof, not the gap: 1.03 GB, 3.00 ms by qmv (349 GB/s) [M]. Only a
  smaller vocabulary or head would move it.
- **The warm-up drop: +11 ms per token** [M]. Measured 52.8 → 63.9 ms over the session. The bench
  report says it is not in the bandwidth probe and hits llama.cpp (−23 %) and mlx-vlm (−22 %)
  too. The same session's 2K cold prefill rises 12.4 → 15.6 s (−21 %), so compute slows down as
  well. Inference [E]: the 9B (8-bit) does not slow down within its session. The batched 9B steps
  drifted 34.5 → 41.7 ms (B = 8) between rounds of one run while B = 1 held at 26.6 ms in every
  round ([bump](../2026-10-12/bump/speed/decode_summary.txt)). The common factor is arithmetic per
  byte: work with more arithmetic per byte follows a falling GPU clock, and a pure 8-bit stream
  does not. A 4/5-bit qmv dequantizes twice as many weights per byte as an 8-bit one, so it may
  sit close enough to the ALU limit to follow the clock. **Not measured** (see the end).

9B (26.7 ms measured against a 24.5 ms roof, 2.2 ms apart):

- No op-class profile of the 9B's B = 1 step exists on the current stack. What is measured:
  - Decode attention at 2K: 0.139 ms per layer × 8 = 1.1 ms for 0.07 GB of KV, i.e. 60 GB/s
    (launch-bound at that size) [M, [verify_att2](../2026-11-16/verify_att2.md), 9B layout
    microbench].
  - lm_head: 3.13 ms per row = 346 GB/s [M, [mrqmm](../2026-10-12/mrqmm.md)].
  - Host: the step runs at its GPU time (period 26.64, step 26.58, wait 0.01 ms) [M,
    [bump](../2026-10-12/bump/speed/decode_summary.txt)].
  - Sampling: +0.8 ms per token (37.4 greedy vs 36.3 sampled, same cells) [M].
- The whole step runs at 322 GB/s-equivalent, so at most ~2–3 ms can be outside the weight
  stream [D].
- The linears' op-by-op sum in [mrqmm.md](../2026-10-12/mrqmm.md) (30.3 ms at 1 row) cannot be
  used: it exceeds the whole pipelined step of the same report (27.0 ms), because each op was timed
  alone.

## 2. Plain decode vs context

Roofs [R] (one row, context = prompt + 128):

| prompt | 9B KV read | 9B roof at 400 / 352 GB/s | 27B KV read (q8 from 5000) | 27B roof at 400 / 352 GB/s |
|---:|---:|---:|---:|---:|
| 2K | 0.07 GB (0.8 %) | 21.5 / 24.5 ms | 0.14 GB (0.9 %) | 39.6 / 45.0 ms |
| 8K | 0.27 GB (3.1 %) | 22.0 / 25.0 | 0.29 GB (1.8 %) | 40.0 / 45.4 |
| 32K | 1.08 GB (11 %) | 24.0 / 27.3 | 1.15 GB (6.8 %) | 42.1 / 47.9 |
| 60K | 2.02 GB (19 %) | 26.4 / 30.0 | 2.14 GB (12 %) | 44.6 / 50.7 |
| 80K | 2.69 GB (24 %) | 28.1 / 31.9 | 2.86 GB (15 %) | 46.4 / 52.7 |
| 128K | 4.30 GB (34 %) | 32.1 / 36.5 | 4.57 GB (23 %) | 50.7 / 57.6 |

**9B, measured** [M, [decode_9b_bench.md](../2026-11-18/decode_9b_bench.md), plain, round 1]:

| prompt | measured | roof at 352 GB/s | share | step growth over 2K | KV bytes added | rate the growth implies |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 37.5 tok/s, 26.7 ms | 24.5 ms | 92 % | | | |
| 8K | 36.4 / 36.5 (code / Russian), 27.4 ms | 25.0 ms | 91 % | +0.77 ms | +0.20 GB | 262 GB/s |
| 32K | 32.8 / 31.9, 30.9 ms | 27.3 ms | 88 % | +4.25 ms | +1.01 GB | 237 GB/s |
| 80K | 28.1, 35.6 ms | 31.9 ms | 90 % | +8.92 ms | +2.62 GB | 293 GB/s |

**The 9B's slowdown with context is explained by the KV bytes alone** [D]. Each added gigabyte of
KV costs what reading it at 240–290 GB/s costs. That is the rate of MLX's one-query kernel on this
layout: 0.486 ms per layer at 32K = 276 GB/s, 0.830 ms at 60K = 303 GB/s [M,
[verify_att2](../2026-11-16/verify_att2.md)]. The share of the roof stays at 88–92 % from 2K to 80K.
The 8K and 32K steps come from single cells of different prompts, so ±3 % noise is normal there.

**27B.** The stand's build (oQ4e, q8 KV) has no clean plain decode measurement at long context. The
bench ran only `auto` there. What exists:

| case | measured [M] | roof at 352 GB/s [R] | share | source |
|---|---:|---:|---:|---|
| uniform 4-bit, fp16 KV, 2K: GPU step | 51.3 ms | 42.2 ms | 82 % | [profile_27b](../2026-11-16/profile_27b.md) §1 |
| same, 32K, MLX decode SDPA | 74.3 ms (attention 17.0 ms) | 48.0 ms | 65 % | same |
| same, 32K, vatt (`QWEN_DECODE_ATT`) | 16.53 tok/s = 60.5 ms (MLX SDPA 14.87) | 48.0 ms | 79 % | [verify_att2](../2026-11-16/verify_att2.md) |
| same, 60K, vatt | 14.37 tok/s = 69.6 ms (MLX SDPA 10.61) | 53.3 ms | 77 % | same |
| oQ4e q8, 32K, stand config + drafter loaded, plain | 11.89 tok/s = 84.1 ms | 47.9 ms | 57 % | [vatt_q8](../2026-11-16/vatt_q8.md) |
| oQ4e q8, 78K, 20–21-token answers | 11.97 tok/s = 83.5 ms | 52.3 ms | 63 % | same |

The last two rows ran in processes slower than the bench. The 78K process read only 12.95 tok/s on
a short prompt, against 18.9 in the bench. Their absolute shares say nothing about the kernels, and
their ratio to short context (0.92) is the only usable figure.

The 27B's KV term is set by the attention kernel's read rate [M, per layer, one query]:

| kernel | 32K | 60K | 80K | 128K |
|---|---:|---:|---:|---:|
| MLX `sdpa_vector`, fp16 (G = 6) | 112 GB/s | 90 GB/s | | |
| vatt fp16 | 238 GB/s | 277 GB/s | 285 GB/s | |
| **vatt q8 (the stand's path)** | **154 GB/s** | **178 GB/s** | **196 GB/s** | 181 GB/s |

Sources: [profile_27b](../2026-11-16/profile_27b.md), [verify_att2](../2026-11-16/verify_att2.md),
[vatt_q8](../2026-11-16/vatt_q8.md). Rates = the layer's KV bytes [R] / the time [M].

On the stand, 16 layers of vatt q8 take 7.4 ms at 32K and 14.6 ms at 80K, against 3.3 and 8.1 ms at
the stream rate [D]. A stand decode estimate built from these parts is 2K step + attention −
attention at 2K. That gives ~59.5 ms (16.8 tok/s) at 32K and ~66.7 ms (15.0 tok/s) at 80K, cool
machine: ~80 % of the roof [E].

**For the 27B the slowdown with context is KV bytes plus the kernel's shortfall on them.** vatt
q8 runs at half the stream rate, so the shortfall equals the bytes term itself. It is the 27B's
one measurable decode lever at long context: 4–6.5 ms per token, 7–10 % [E].

## 3. Batched decode (9B)

The roof of a step of B rows is the larger of two terms [R]:

- bytes: the weights once + every row's KV + 2 × GDN state per row;
- FLOPs: 2 × (linear + head params) × B + attention.

| B | ctx / row | GB per step [R] | roof: bytes at 352 / FLOPs at 9.5 TFLOPS [R] | roof tok/s total (per row) | measured [M] | measured tok/s total (per row) | share | source |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1K | 8.57 | 24.3 / 1.7 ms | 41 (41) | 26.6–27.1 ms | 37–38 | 90–92 % | [mrqmm](../2026-10-12/mrqmm.md), [bump](../2026-10-12/bump/speed/decode_summary.txt) |
| 8 | 1K | 9.53 | 27.1 / 13.5 ms | 296 (37.0) | 34.1 (mrqmm), 34.5 (bump round 1), 41.7 (bump rounds 2–3, quoted in [models.md](../../models.md)) | 235 / 232 / 192 (29.3 / 29.0 / 24.0) | 79 / 78 / 65 % | same |
| 16 | 1K | 10.62 | 30.2 / 27.0 ms | 530 (33.1) | 51.8 (mrqmm), 52.6 (bump round 1), 61.4 (rounds 2–3) | 309 / 304 / 261 (19.3 / 19.0 / 16.3) | 58 / 57 / 49 % | same |
| 8 | 12K | 12.48 | 35.5 / 14.7 | 226 (28.2) | 65.8 | 122 (15.2) | 54 % | [rattn](../2026-10-16/rattn_microbench.md) |
| 8 | 20K | 14.63 | 41.6 / 15.6 | 193 (24.1) | 72.2 | 111 (13.9) | 58 % | same |
| 8 | 30K | 17.31 | 49.2 / 16.8 | 163 (20.3) | 85.4 | 94 (11.7) | 58 % | same |

- **Up to 8 rows the roof is bytes.** The weights are read once, so 8 rows cost the roof of 1 row +
  ~1 GB (KV + GDN state). mrqmm keeps the 8-row linears at 32.9 ms against 30.3 for one row
  (op-by-op sums, [mrqmm](../2026-10-12/mrqmm.md)). The 8-row step sits at 65–79 % of its roof
  depending on the machine's state that minute.
- **At 16 rows the step sits on the ridge.** Bytes (30.2 ms) and FLOPs (27.0 ms at the GEMM rate)
  nearly meet. The docs' kernel-bound limit applies here: "16 rows are MMA-bound (~5.8 TFLOPS)"
  ([kernels.md](../../kernels.md)). The 16-row linears take 46.3 ms = 5.5 TFLOPS [R from M] against
  26.7 ms at 9.5. That ~20 ms is most of the 22-ms gap. The GDN state is 1.65 GB of the 10.6 GB a
  16-row step moves [R].
- **At long context per-row attention takes 25–38 % of a B = 8 step** [M,
  [rattn](../2026-10-16/rattn_microbench.md)]. A ragged multi-row kernel brought −3.5 % at B = 8
  and −12 % at B = 16 there, and was not integrated. That run's non-attention step (47–49 ms) is
  itself 1.4× the whole 1K step of [mrqmm.md](../2026-10-12/mrqmm.md). Its absolute shares carry
  that run's drift; only its in-run attention shares are firm.
- **End to end** through the gateway, ~610-token prompts, 1024-token answers: 142 tok/s at c = 8
  and 170 at c = 16 [M, [decode.md](../../decode.md)]. That is 48 % / 32 % of the 1K step roofs.
  The difference is prefill (serialized, arriving in waves) and TTFT, not the step.
- For comparison, the uniform 4-bit 27B (fp16 KV, ~600-token prompts) [M,
  [profile_27b](../2026-11-16/profile_27b.md) §5]: steps of 80.2 / 103.2 / 166.8 ms at
  B = 3 / 8 / 16 against roofs of 44.0 / 49.0 / 86.8 ms (47–55 %) [R]. At 16 rows the 27B's roof is
  FLOPs, not bytes. The oQ4e's batched decode (B ≥ 3) is not gated
  ([MAP.md](../../MAP.md)).

## 4. Cold prefill

FLOPs per prompt token and the time roof [R]:

| model | S | linears | attention (mean per token) | GDN | total GFLOP/token | attention share of FLOPs | roof at 10.4 / 9.5 TFLOPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9B | 2K | 13.84 | 0.13 | 0.10 | 14.07 | 1.0 % | 2.8 / 3.0 s |
| 9B | 8K | 13.84 | 0.54 | 0.10 | 14.48 | 3.7 % | 11.4 / 12.5 s |
| 9B | 32K | 13.84 | 2.15 | 0.10 | 16.09 | 13 % | 50.7 / 55.5 s |
| 9B | 80K | 13.84 | 5.37 | 0.10 | 19.31 | 28 % | 152 / 167 s |
| 9B | 128K | 13.84 | 8.59 | 0.10 | 22.53 | 38 % | 284 / 311 s |
| 27B | 2K | 48.70 | 0.40 | 0.31 | 49.41 | 0.8 % | 9.7 / 10.7 s |
| 27B | 8K | 48.70 | 1.61 | 0.31 | 50.62 | 3.2 % | 39.9 / 43.6 s |
| 27B | 32K | 48.70 | 6.44 | 0.31 | 55.45 | 12 % | 175 / 191 s |
| 27B | 78K | 48.70 | 15.34 | 0.31 | 64.35 | 24 % | 483 / 529 s |

**Measured** [M]: the worker's own time to the first token (`server_stats` in the raw session JSON;
it includes ~0.06 s of fixed request cost, the TTFT of a cache hit):

| model | S | measured | tok/s | effective TFLOPS (all FLOPs) [R] | share of 10.4 / 9.5 | note | source |
|---|---:|---:|---:|---:|---:|---|---|
| 9B | 2K | 3.50 s | 585 | 8.2 | 79 / 87 % | median of 18 cold cells (3.49–3.71) | [raw/bench9](../2026-11-18/raw/bench9) |
| 9B | 8K | 13.91–13.97 s | 586–589 | 8.5 | 82 / 90 % | code, Russian | same |
| 9B | 32K | 65.92 / 70.66 s | 497 / 464 | 8.0 / 7.5 | 77 / 84 %, 72 / 79 % | code / Russian | same |
| 9B | 80K | 218.29 s | 375 | 7.3 | 70 / 76 % | code | same |
| 9B | 8K / 32K / 64K / 120K | 14.1–14.7 / 71.3–76.6 / 165.2 / 390.9 s | | 8.1–8.4 / 6.9–7.4 / 7.2 / 6.9 | | in-process, 2026-10-12 | [prefill_profile](../2026-10-12/prefill_profile.md) |
| 27B | 2K | 12.38 s cool, 15.5–15.7 warm | 165 / 131 | 8.2 / 6.5 | 79 / 86 % cool | plain | [raw/bench27](../2026-11-17/raw/bench27) |
| 27B | 8K | 51.16 / 52.72 s | 160 / 155 | 8.1 / 7.9 | 78 / 85 % | `auto` (drafters' prompt work included) | same |
| 27B | 32K | 279.76 / 287.84 s | 117 / 114 | 6.5 / 6.3 | 62 / 68 % | `auto` | same |
| 27B | 32K | 281.5 s; 295.5 (fp16 KV) / 311.8 (q8) | 105–117 | 5.8–6.5 | 56–62 % | DFlash stand configs, other days | [oq4e_speed](../2026-11-15/design/oq4e_speed.md), [vatt_q8](../2026-11-16/vatt_q8.md) |
| 27B | 60K | 567.8 s | 106 | 6.4 | 62 % | DFlash stand | [oq4e_speed](../2026-11-15/design/oq4e_speed.md) |
| 27B | 78K | 924.5 (fp16 KV) / 968.5 s (q8) | 84 / 81 | 5.4 / 5.2 | 52 / 50 % | DFlash stand | [vatt_q8](../2026-11-16/vatt_q8.md) |

**Fit t(S) = a·S + b·S²** (least squares on the relative error) [R]:

| data | a | b | linear term's rate (13.94 GFLOP/token / a) | quadratic term's rate (attention FLOPs / b) | residuals |
|---|---:|---:|---:|---:|---|
| 9B bench, 2K–80K, 6 cells | 1.634 ms/token | 12.80 ns/token² | **8.53 TFLOPS** | **5.12 TFLOPS** | −4.8 … +2.4 % |
| 9B in-process 2026-10-12, 8K–120K, 6 runs | 1.709 ms/token | 12.71 ns/token² | 8.15 TFLOPS | 5.16 TFLOPS | −9.1 … +5.4 % |
| 27B, 2K plain + 8K / 32K `auto`, 3 cells | 5.743 ms/token | 83.24 ns/token² | 8.53 TFLOPS | **2.36 TFLOPS** | −2.2 … +2.9 % |
| 27B, the same with 6 % / 10 % removed from the `auto` points [E] | 5.64 / 5.56 | 70.2 / 62.7 | 8.70 / 8.81 | 2.80 / 3.14 | |

Share of the time in the quadratic term, b·S² / t(S) [R, the 9B bench fit]:

| S | 2K | 8K | 32K | 80K | 120K (in-process fit) |
|---|---:|---:|---:|---:|---:|
| 9B: b·S² share of the time | 1.6 % | 6.0 % | 20 % | 39 % | 48 % |
| 9B: attention share of the FLOPs | 1.0 % | 3.7 % | 13 % | 28 % | 37 % |
| 27B: b·S² share of the time (3-point fit, 0–10 % `auto` removed) | 2.9 % | 8–11 % | 27–32 % | 47–53 % (78K) | |

- **Short-context prefill is at the compute roof.**
  - Both models run their linears at 8.5 TFLOPS: 82 % of the nominal 10.4, 90 % of MLX's fp16 GEMM
    (9.5) and ~95 % of pfqmm's isolated 9.0.
  - At 2K–8K that is the whole story: the GEMMs are 83–91 % of a slab at offsets 0–8K
    ([prefill_profile](../2026-10-12/prefill_profile.md)).
  - Dequantizing to an fp16 GEMM is a recorded dead end (the GPU is at ~8 TFLOPS either way,
    [prefill.md](../../prefill.md)).
- **The 9B's long-context decline is attention.**
  - The time per token rises from 1.71 ms at 2K to 2.66 ms at 80K. The fit's linear term stays at
    1.63 ms/token; the quadratic term grows from 0.03 to 1.05 ms/token. The two 9B datasets (bench
    and in-process, a month apart) agree on b to 1 %.
  - The quadratic term runs at 5.1 TFLOPS. The fused head_dim-256 kernel measured 5.7–6.9 TFLOPS in
    isolation and 5.7 in the slab profile [M, [prefill_profile](../2026-10-12/prefill_profile.md)],
    and below 32K keys the unfused path runs.
  - What could be taken [E]: at the kernel's best isolated rate, 22 s of 220 s at 80K (10 %) and
    3.5 s of 67 s at 32K (5 %). At the GEMM rate, which no attention kernel here has reached, 18 %
    and 9 %.
- **The 27B's quadratic term runs at half the 9B's rate** (2.4–3.1 TFLOPS) [E].
  - The 78K measurements lie within −1.4 … +3.3 % of the fit. The 60K one is 14 % below it, and the
    other 32K runs (other days) up to 11 % above.
  - Taken at face value, the attention of a 27B prefill costs 27–32 % of a 32K cold prefill and
    ~50 % of a 78K one.
  - At the 9B's 5.1 TFLOPS it would save 26–48 s at 32K and 150–270 s at 78K [E].
  - Candidate causes, none measured:
    - the stand's `QWEN_SDPA_FUSED_MIN_KV=8192`, which takes the fused kernel from 8K keys. Below
      ~28K keys the default path is 5–12 % faster per call on the 9B layout
      ([prefill.md](../../prefill.md), dead ends);
    - the dequantization of the q8 KV per slab (`QWEN_KVQ_PREFILL_FUSED`). But the fp16-KV 78K run
      is as slow (924.5 vs 968.5 s), so this is not the main cause;
    - the 27B's G = 6 layout in the steel attention kernel.

## Where the repo's own docs disagree

1. **[prefill.md](../../prefill.md)**: "decode unchanged (bandwidth-bound, ~28 ms/token ≈ 9.5 GB /
   400 GB/s)". 9.5 GB / 400 GB/s is 23.8 ms, not 28. And 9.5 GB includes the 1.08 GB embedding table,
   which a step does not read: a step reads 8.61 GB. The measured 26.7 ms ≈ 8.61 GB at 322 GB/s.
2. **[models.md](../../models.md) and [oq4e_speed](../2026-11-15/design/oq4e_speed.md)**: oQ4e "LM
   ~14.85 GiB vs ~14.09 for the uniform 4-bit (from the headers, MTP excluded)", ×1.054.
   - The headers give 15.155 GiB for the oQ4e language model (embedding included, MTP and vision
     excluded), ×1.075 of the uniform model's 14.094.
   - The uniform figure matches; the oQ4e figure is short by 0.30 GiB, exactly the MTP head's size,
     as if it had been subtracted twice.
   - The measured ratio of the linears' time, 1.072–1.078 ([oq4e_speed](../2026-11-15/design/oq4e_speed.md)
     step 1), agrees with the headers, not with 1.054. Its "H2, bytes: +0.76 GiB" should read
     +1.06 GiB.
3. **[decode.md](../../decode.md)**: "9B decode step 41 / 51 / 90 / 127 / 133 ms at B = 1 / 2 / 4 /
   8 / 16 (measured 2026-10-11/12)". [mrqmm.md](../2026-10-12/mrqmm.md) of the same date measures
   the same stock-qmm path at 27.0 / 31.1 / 55.9 / 86.3 / 92.6 ms. [models.md](../../models.md)
   gives 26.6 ms at B = 1. The decode.md row is ~1.5× of every other figure and still reads as
   current.
4. **9B batched step, two figures for the same thing.**
   - [models.md](../../models.md) quotes 41.7 / 61.4 ms at B = 8 / 16 (bump rounds 2–3).
     [kernels.md](../../kernels.md) quotes 34 / 52 ([mrqmm.md](../2026-10-12/mrqmm.md)), and
     round 1 of the same bump file reads 34.5 / 52.6.
   - Not an error, a ±20 % drift. The batched steps move with it while B = 1 holds at 26.6 ms in
     all three rounds. Both are shown above.
5. **[kernels.md](../../kernels.md), mrqmm**: "(a 1-row qmv step is 30)". That is an op-by-op sum,
   30.3 ms, and it exceeds the whole pipelined B = 1 step measured in the same report, 27.0 ms. Per-op
   timing inflates it; it is not the step's linear time.
6. **Two KV figures for the 27B.** The 34 KiB/token for the 27B applies from 5000 tokens on
   (`quantized_kv_start`). Below that the 27B's KV is fp16, 64 KiB/token. That matters for the 2K
   roof (0.14 GB, not 0.07). [models.md](../../models.md) says so in the `stream_generate` line,
   not in the per-model figures.
7. **"MLX's decode SDPA reads ~90 GB/s"** ([kernels.md](../../kernels.md)) holds for the 27B layout
   (G = 6). On the 9B layout (G = 4) the same kernel reads 276–303 GB/s
   ([verify_att2](../2026-11-16/verify_att2.md)), which is why `QWEN_DECODE_ATT` stays off there.
   This is consistent across the docs, but easy to misquote.

## Not measured (GPU jobs that would settle each point)

1. **9B decode op classes at B = 1** (`scripts/perf/prof/decode_classes.py` on the 9B at 2K / 32K /
   80K, as [profile_27b](../2026-11-16/profile_27b.md) §1 did for the 27B). This splits the 9B's
   2.2 ms gap.
2. **27B oQ4e q8 plain decode at 8K / 32K / 80K in a clean session**: plan `ctx` for an
   `ours-oq4e-plain` system with an in-process 2K reference. The bench ran only `auto` there, and
   the two vatt_q8 numbers come from slow processes.
3. **27B prefill op classes on the stand's env** (`prefill_prof.py` at offsets 0 / 8K / 32K / 78K,
   q8 KV, `QWEN_KVQ_PREFILL_FUSED=1`, `QWEN_SDPA_FUSED_MIN_KV` 8192 vs 32768), plus plain (not
   `auto`) cold prefills at 8K / 32K. This tests the inferred 2.4–3.1 TFLOPS attention, item 1 of
   the summary.
4. **The 27B's in-session slowdown.** A 10-minute 27B plain decode with the GPU frequency and power
   logged (`powermetrics`), plus interleaved short bandwidth and qmv-by-bits probes (4 / 5 / 8-bit).
   This separates a clock state from memory and tests the "low-bit qmv follows the clock" inference.
5. **27B oQ4e batched decode (B = 3 … 16)**: not gated ([MAP.md](../../MAP.md)); only the uniform
   4-bit at ~600 tokens exists.
6. **9B batched step at B = 8 / 16 on today's code with an in-run bandwidth probe.** The 1K figures
   spread 34.1–41.7 / 51.8–61.4 ms across runs.
7. **9B cold prefill at 2K / 8K / 32K / 80K in one process, interleaved.** The bench has one cell
   per length at long context; the 32K code and Russian cells differ by 7 %.

## Reproduce

```zsh
python3 scripts/perf/roof/roof.py                      # every [R] number above, as markdown tables
python3 scripts/perf/roof/roof.py --bw-measured 338    # e.g. at the session probe's rate
python3 scripts/perf/roof/test_roof.py                 # CPU-only checks (shapes vs headers, fit, raw TTFTs)
```

`roof.py` finds `weights/` in the checkout or a parent dir (`ROOF_WEIGHTS` overrides). Without the
weights it falls back to built-in copies of the two configs' dimensions and to the sizes in
[models.md](../../models.md), and says so in its first table.
