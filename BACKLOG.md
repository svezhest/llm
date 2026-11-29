# Backlog

---

# PRIORITY: Qwen4 (as soon as open weights exist)

State on 2026-11-19, from secondary coverage and posts on X (no primary Alibaba post was found):
Qwen4-Max is out as a cloud model only (preview 2026-11-11, launch 2026-11-16, weights closed).
Alibaba says smaller Qwen4 models will get open weights "soon", without a date; the sources disagree
on whether a 27B is confirmed. Unsloth posted that Qwen4-27B will run on 16 GB of RAM (and that a
12 GB variant is in work) with GGUFs on a new version of Unsloth Dynamic (3.1). No weights, model
card or GGUF files exist yet. "16 GB" most likely means a 3-bit quant of a 27B (the Qwen3.8-27B
`UD-Q3_K_XL` file is 13.4 GB), the same size class as our 27B stand, not a lighter model.

Check for a release at most once a day. When a model card or weights appear:

- [ ] Read the card and `config.json`: model type, layer pattern (GDN / full attention), hidden
      size, vocabulary, whether the checkpoint keeps an MTP head, the chat template (thinking,
      `reasoning_effort` levels). This decides how much of the worker carries over: the fast paths
      (quantized-linear kernels, the fused GDN, the verify kernels) are written for `qwen3_5`.
- [ ] Choose the checkpoint: an existing MLX conversion or our own quant; memory target as for
      the 27B stand (a working limit of 24 GiB on the 32 GB machine, [docs/models.md](docs/models.md)).
      A download needs the owner's OK.
- [ ] Smoke on the plain MLX path, then the kernels' self-tests at load, the KV format check (KL
      harness) and the greedy identity corpus.
- [ ] Drafters: split the MTP head if the checkpoint has one (`scripts/perf/mtp/split_mtp.py`);
      look for a DFlash drafter trained for the model; gate `auto` (`scripts/perf/mtp/gate_auto.sh`).
- [ ] The benchmark matrix against llama.cpp (Unsloth's GGUF) and stock mlx-vlm, as for the 27B and
      the 9B ([docs/perf/2026-11-17](docs/perf/2026-11-17/), [docs/perf/2026-11-18](docs/perf/2026-11-18/)).

---

# PRIORITY: qwen-server (production inference service)

Replace the test CLI (`chat.py`) with a real service: Rust gateway + thin Python MLX
worker, talking over **gRPC**, with metrics (Prometheus pull), Grafana, request
queue, and proper leveled logging.

## Locked decisions
- **Public API**: OpenAI-compatible HTTP/SSE (`/v1/chat/completions`) — cross-OS clients (Pi, Open WebUI, curl).
- **Gateway ↔ worker transport**: **gRPC** (tonic in Rust, grpcio in Python). Network + cross-OS + native streaming. Same `.proto` is the single source of truth. Loopback for the local case; ready for remote/heterogeneous workers (Case B) with no redesign.
- **Worker pool**: bounded request **queue + 1 MLX worker** (model ~18–20 GB → only one copy fits in 32 GB). Queue depth + wait time are metrics. The worker batches continuously (see P8).
- **"pooling" = metrics pooling**: Prometheus scrapes (pulls) the gateway `/metrics`.
- **Images**: passed as **paths/URLs**, not bytes (keeps the wire text-only).
- **Language split**: Rust for everything (gateway, API, pool, metrics, logging, gRPC client); Python only where MLX is loaded (worker = load + generate). No PyO3 — process isolation.

## Architecture
```
            HTTP/SSE (OpenAI API)                gRPC (server-streaming)
 clients ───────────────────────► [qwen-gateway] ───────────────────► [mlx-worker]
 (any OS, remote)                   Rust / axum     Generate stream      Python / grpcio
                                    - OpenAI /v1        of Event           - mlx-vlm load() once
                                    - request queue (1)                    - generate() → tokens
                                    - /metrics (Prometheus)                - Cancel / Shutdown
                                    - tracing logs
                                         ▲ scrape
                    [Prometheus] ────────┘────────── [mac-exporter] (powermetrics: GPU/ANE/mem/watt)
                         │
                    [Grafana]  ◄── dashboards     [Loki] ◄── [Promtail] ◄── gateway+worker logs
```

## Repo layout (proposed)
```
qwen-server/
  proto/worker.proto              # gRPC contract (shared source of truth)
  gateway/         (Rust)         # axum HTTP + tonic gRPC client + queue + metrics + tracing
    Cargo.toml  build.rs  src/{main,api,pool,metrics,worker_client,logging}.rs
  worker/          (Python)       # grpcio server, mlx-vlm; load + generate only
    pyproject.toml  worker.py  gen_proto.sh
  exporter/        (Rust)         # powermetrics → /metrics (mac GPU/ANE/mem/watt)
  deploy/
    docker-compose.yml            # prometheus + grafana + loki + promtail
    prometheus.yml  grafana/dashboards/*.json  loki/  promtail/
    launchd/*.plist               # KeepAlive services for gateway + worker + exporter
  README.md
```

## worker.proto (gRPC service)
```proto
syntax = "proto3";
package qwenworker;

service Worker {
  rpc Generate(Request) returns (stream Event);   // server-streaming token stream
  rpc Cancel(CancelReq) returns (Ack);
  rpc Health(Empty)     returns (HealthReply);
  rpc Shutdown(Empty)   returns (Ack);
}

message Request {
  string id = 1;
  repeated Message messages = 2;       // OpenAI-style chat
  repeated string images = 3;          // PATHS/URLs, not bytes
  Params params = 4;
}
message Message { string role = 1; string content = 2; }
message Params {
  uint32 max_tokens = 1; float temperature = 2; float top_p = 3;
  bool enable_thinking = 4; uint32 thinking_budget = 5;   // 0 = unlimited
  optional uint64 seed = 6; repeated string stop = 7;
}

message Event {
  string id = 1;
  oneof kind { Start start = 2; Token token = 3; Done done = 4; Error error = 5; }
}
message Start { string role = 1; }
message Token { string text = 1; bool thinking = 2; }   // thinking=true while inside <think>
message Done  { string finish = 1; Usage usage = 2; }
message Error { string kind = 1; string msg = 2; }
message Usage {
  uint32 prompt_tokens = 1; uint32 gen_tokens = 2;
  float tps = 3; uint32 ttft_ms = 4; float peak_gb = 5;
}

message CancelReq { string id = 1; }
message HealthReply { bool ready = 1; string model = 2; uint32 load_ms = 3; }
message Ack {} message Empty {}
```

## Phases & tasks

> Implemented under `qwen-server/`. End-to-end verified 2026-06-08: worker loads
> in ~7s, gateway streams OpenAI SSE + non-stream, metrics/gauges correct,
> cancel-on-disconnect fires, reasoning budget force-closes `<think>`.

### P0 — proto + scaffolding ✅
- [x] `proto/worker.proto`; field numbers locked.
- [x] Rust workspace (`gateway`, `exporter`) + `build.rs` with tonic-build (compiles clean).
- [x] Python `worker/` with grpcio + `gen_proto.sh` → `worker_pb2*.py`.

### P1 — Python MLX worker (thin) ✅
- [x] grpcio server implementing `Worker`. `Health` returns ready/model/load_ms.
- [x] Load `mlx-vlm` once at startup (path = `~/models/Qwen3.6-35B-A3B-UD-MLX-3bit`).
- [x] `Generate`: apply_chat_template (with `enable_thinking`), `stream_generate` → `Start`/`Token`/`Done`; exceptions → `Error{kind}`.
- [x] **Reasoning budget**: native mlx-vlm `thinking_budget` kwarg (forces `\n</think>` into the token stream — KV cache stays consistent). Replaced the earlier manual-splice crutch. `_GenState` now only tags thinking vs answer. Verified: budget=30 → cut + correct answer.
- [x] **KV cache q4 @ 64K**: weights are 3-bit, so a 4-bit KV cache (`kv_bits=4`, group 64, fp16 warmup first 5000 tok) is the balanced match — 64K ≈ 1.3 GB. `MAX_CONTEXT=65536`.
- [x] **Prompt-length validation (incl. vision)**: worker counts real input_ids via `prepare_inputs` (expands image tokens, same path generation uses); text-only `encode` fallback. If ≥ MAX_CONTEXT → `Error{context_length_exceeded}` (gateway → HTTP 400) BEFORE generation (no OOM). Generation clamped to remaining budget; `prompt_tokens` logged. Verified: 80k text → 400; 1536×1024 img = 1558 tok; 4096×2645 img = **10644 tok** (text-only count would say ~15 — why vision counting is mandatory).
- [x] `Cancel`: cooperative stop via per-id `threading.Event`, checked each token.
- [x] Python `logging` with levels, to stdout.

### P2 — Rust gateway (axum + tonic) ✅
- [x] tonic gRPC client; reconnect/backoff; awaits `Health` ready (sets `qwen_worker_up`).
- [x] **Request queue**: bounded `Semaphore` admission (503 on overflow) + in-flight semaphore (was `Semaphore(1)`; since P8 its size is the worker's `max_batch`); depth/in-flight gauges.
- [x] OpenAI API: `POST /v1/chat/completions` (stream + non-stream), `GET /v1/models`, `GET /health`.
- [x] SSE: worker `Event` → `chat.completion.chunk` (thinking → `reasoning_content`); `ReqGuard` Drop propagates `Cancel` on disconnect + frees slots + refreshes gauges.
- [x] Maps max_tokens, temperature, top_p, stop, seed, enable_thinking, thinking_budget; vision via OpenAI `image_url` content parts → `images` paths/URLs.

### P3 — Logging (classical leveled) ✅
- [x] `tracing` + `EnvFilter` (`RUST_LOG`); `LOG_FORMAT=json` for Loki.
- [x] Per-request info logs (id, finish, tokens). Worker `logging` aligned. Promtail labels by `level`.
- [ ] (later) richer per-request span with queue-wait timing.

### P4 — Metrics (Prometheus pull / "pooling") ✅
- [x] `/metrics` via `metrics-exporter-prometheus`.
- [x] requests_total{status}, request_duration, ttft, tokens_generated, queue_depth, in_flight, worker_up, errors_total{kind}, cancellations.
- [x] `exporter/` (Rust): wraps `powermetrics` → GPU busy/freq, ANE, GPU/package watts → `/metrics` (needs root).

### P5 — Prometheus + Grafana + Loki (docker-compose) ✅
- [x] `deploy/docker-compose.yml`: prometheus, grafana, loki, promtail.
- [x] `prometheus.yml` scrapes gateway + mac-exporter via `host.docker.internal`.
- [x] Promtail tails `logs/*.log` → Loki; Grafana datasources + dashboard auto-provisioned.
- [x] Grafana dashboard JSON: ttft/duration/tok-s, queue/in-flight, errors, GPU/watts, logs panel.
- [ ] (todo) `docker compose up` smoke test (not yet run on this machine).

### P6 — Resilience (launchd) — "pod-like" ✅
- [x] launchd plists (KeepAlive + RunAtLoad + ThrottleInterval) for gateway, worker, exporter.
- [x] `watchdog.sh`: curl `/health` → `launchctl kickstart -k` if wedged.
- [ ] (todo) load plists + verify auto-restart on this machine.

### P7 — wrap-up
- [x] README: run order, env table, observability, resilience.
- [ ] (opt) make `chat.py` a thin client of the OpenAI endpoint (kept as offline tool for now).

### P8 — Continuous batching ✅ (2026-10-12)
- [x] One scheduler thread owns MLX; per-row KV caches + stacked GDN state, one `(B,1)` forward per step; prefill serialized and time-shared; admission by memory reservation; gateway in-flight = `HealthReply.max_batch` (default 16). B=1 byte-identical to the serialized worker; 9B c=16 × 1024 tokens 170 tok/s vs ~23 serialized (final bench, with mrqmm). CPU tests: `cd src/worker && uv run --group dev pytest -q --ignore tests/test_mrqmm.py` (test_mrqmm needs Metal / the GPU).
- [x] Final end-to-end benchmark (2026-10-12, `docs/perf/2026-10-12/final_bench.md`): 256-token answers c = 1/2/4/8/16 → 31 / 49 / 83 / 110 / 116 tok/s (serialized 32 at every c; old code 22); 1024 tokens c=8/16 → 142 / 170; prefill TTFT 8K 22.1 → 17.2 s. Table in docs/decode.md (Continuous batching).
- [x] mlx 0.32.3 / mlx-vlm 0.7.6 bump, mlx-lm dropped (2026-10-12): the 8 patches + `QWEN_VERIFY_EXACT_MAX_T` (8) + `QWEN_GDN_FUSE` (0.7 lost the fused GDN decode in-projection; re-added with row views, no extra memory) + a fix to the fused-SDPA gate (it read `keys.shape` on a quantized cache's tuple: every 27B/35B prompt past 5K tokens failed). Old → new KL 9B 1.5e-5, 27B 9e-5, 35B 6e-3 (= its fp16 rounding floor, checked vs fp32); decode equal, 35B prefill −9%, 9B −3.5 GB loaded, DFlash 32 → 48 tok/s. `QWEN_GDN_FAST` measured no faster: off.
- [x] Slab 2048 at every offset for fp16 KV with the fused SDPA (2026-10-12, `_step`): per token ×1.28 at 120K (fused SDPA 5.7 vs 3.8 TFLOPS at slab 546); quantized-KV models keep the budget shrink; a short slab whose scores would pass `PREFILL_BUDGET` takes the fused kernel; below 32K keys the budget rule still applies, the prefill reserve covers max(budget, step × 32K); fused SDPA probed at load (off → old policy), policy frozen at load. Trade-off: a 120K slab stalls decode rows ~9 s per tick.
- [x] Prefill profile + `pfqmm.py` (2026-10-12, `QWEN_PFQMM=1`): op-class profile of a 9B slab (GEMMs 91% at offset 0 → 41% at 120K, attention 1% → 54%); MLX's qmm_t with 64-row tiles via `metal_kernel` from the wheel's headers: 8.1 → 9.0 TFLOPS, bit-identical. 9B full prefill ×1.23 / 1.20 / 1.22 / 1.27 at 8K / 32K / 64K / 120K (with the fixed slab); 120K peak −1.0…1.4 GB. Tests: `tests/test_pfqmm.py` (CPU rules; `PFQMM_GPU=1` for the kernel). Raw: `docs/perf/2026-10-12/prefill_profile.md`.
  - [x] Mixed last tile (2026-10-17): MLX's 32-row tile for a last tile of ≤ 32 rows, taken at every M ≥ 64 where MLX runs qmm_t (was ≥ 128 and a 6 % padding rule that left half of M < 512 on MLX): GEMM time ×1.06–1.19 at M % 64 ∈ (0, 32] below 512, slab 416/288 ×1.05–1.10 in-model, bit-identical; full tiles unchanged. Tile/swizzle alternatives: none ≥ 5 %. `docs/perf/2026-10-17/pfqmm_short_slabs.md`.
- [ ] Prefill attention at long context: the fused head_dim-256 kernel (BQ 32, BK 16, WM 4, WN 2) runs 5.7–6.9 TFLOPS and is 54% of a 120K slab. Tried and slower: WN=1, Q in registers, BK 32, chunked unfused attention with an LSE merge; BQ 64 does not fit (512 threads > 448, or 46 KB threadgroup memory). Needs a new kernel design (e.g. more query rows per simdgroup with Q in registers, MFA-style).
- [ ] pfqmm for the 35B MoE experts: prefill routes through `gather_qmm` (32×32 tiles too) / `gather_qmm_rhs`; the 64-row tile trick may carry over to the sorted-expert path. 27B/35B dense linears already take pfqmm.
- Rejected (prefill, 2026-10-12): `QWEN_GDN_FAST` (×1.024 per slab but KL 0.013 on 8K real tokens), mx.compile of elementwise chains (≤ ~1% of a slab is fusable), KV preallocation instead of the per-slab concat (no speed gain, peak +0.3 GB; an eager variant also changed long-context bytes), fusing the GDN b/a in-projection into qkv/z for prefill (0.5%, and MLX runs b/a with split-K so not bit-identical), async_eval pipelining across slabs (host < 0.2%), other fused-attention tiles, chunked unfused attention.
- [x] Prompt cache under batching, phase 1 (2026-10-12; reviews `docs/perf/2026-10-12/design/prompt_cache_opt*.md`, bench `prompt_cache_bench.md`): turn N+1 absorbs turn N's entry (the covered rule never fired), thinning keeps the system-block end + last 3 message starts, unquantized floor entry kept on 27B/35B, decode time share after a prefill's last slab (no starvation by a burst of hits), failed store no longer fails the request, cache counted live in the batch budget + LRU eviction on demand (was a static −3 GiB), `usage.prompt_tokens_details.cached_tokens` + `qwen_gateway_cached_tokens_total` + Health counters + `gap=` in the store log. All byte-identical (CPU tests `tests/test_prompt_cache.py`).
- [x] Prompt cache, segment-sharing store (2026-10-12, plan `docs/perf/2026-10-12/design/cascade_plan.md` Part A A1+A2): entries are chains of immutable KV segments shared between entries (a store copies only `[at, len)` out of the row; no view of the row's buffer, so its first decode write is in place), restore = one concatenate into the first update's buffer (bit-identical), unique-byte accounting, refcounted eviction (16 × 8K siblings: ~1.38 GB for all 16 by the plan's estimate, pending the GPU measurement, vs 6 kept in 3.18 GB measured). Review findings (`reviews/prompt_cache_phase1.md`) 1–5 + 7: admission keeps the entry it would resume from (`peek`, ≥ one slab deep), evicts nothing in vain, store bounded by the batch headroom, `_regrow` keeps the running prefill's parent, no sub-`quantized_kv_start` checkpoints on quantized entries, `queue_ms` until the first slab. Tests `tests/test_segments.py` (every resumable position of every entry bitwise == a cold prefill, fp16 + q8). Partial-A review (`reviews/segments_partA.md`) 1–5: a store that cannot keep its entry changes nothing (sized before the copy, no absorb / evict), bounded wait for a kept entry (`QWEN_PROMPT_CACHE_KEEP_TOKENS` 8192 / `_KEEP_WAIT_S` 10 s), the snapshot closure lets go of the parent after its store (DFlash), `ttft_ms` documented as from prefill start. Not done: A3 (dead-tail trim on absorb, end states dropped first under pressure).
- [x] Cascade decode attention for rows sharing a prompt prefix (plan `docs/perf/2026-10-12/design/cascade_plan.md` Part B; inexact at B ≥ 3, mrqmm's numerics class). B1 `src/worker/cascade.py` (kernel + `PrefixGroup`, `tests/test_cascade.py`); B2+B3 (2026-10-12) wired into the scheduler: `_rows_attention` step plan (ungrouped rows bit-identical), formation on join by token prefix at a common slab end (≥ `QWEN_CASCADE_MIN_ROWS` 8 rows, ≥ `_MIN_PREFIX` 4096 tokens), joins, take on finish, P/2 leave rule, dissolve at < 3 members (covers B ≤ 2) / memory rule at real lengths (`_group_wins`; review `reviews/cascade_b2b3.md` finding 2), per-group charge (fp32 prefix + stack at the longest reservation + score and copy transients), review `cascade_b2b3` findings 1–10 applied (no reference cycles, eager per-row copies in `add`, batch-ordered members, …), Health `cascade_groups`/`cascade_rows`, `QWEN_CASCADE_CHECK`. B4 GPU gate passed (`docs/perf/2026-10-12/cascade_gpu.md`: top-1 ≥ 99.71 %, KL +0–13 % over the per-row batch; step 8K × 16 66.4 → 53.7 ms ×1.24, 32K × 8 83.6 → 68.2; 16 × 32K all admitted, peak 25.3 → 23.2 GB; 16 × 8K active −3 GiB). Re-review `reviews/cascade_b2b3_fixes.md` A–D + nits applied (CPU): optional releases checked with the group alive (no credit for its shrink) and staged one member per decode step; both guards count the prompt cache's live bytes (refuse, never evict); `_group_bytes` floor = prefix + stacks + 2 contiguous rows (the unchecked forced release fits the charge; 3-row groups no longer win); `_GroupRef` dead-row error; no duplicate group on a refused row's prefix. **Default flipped to `QWEN_CASCADE=1`** (fp16 KV + prompt cache + max_batch ≥ 3 only; `0` = the per-row path bit for bit). Next: profile the 32K × 16 step (92 ms vs ~62 projected; step_prof `--ctx 32k-shared`); `QWEN_CASCADE_CHECK` on an entry made by a DFlash prefill (untested); retrace cost (not measured separately); re-measure the formation transient (+2.2 GB at 8 × 32K) and the post-B4 floor / staging on the GPU.
- [x] AppWorld agentic load (2026-10-16, `docs/perf/2026-10-16/`): replay bench of the recorded traces (`scripts/perf/agentic/replay.py` + `memsampler.py`/`sched_timer.py`/`worker_log.py`): 8 episodes = 17–20 requests/min, the scheduler spends 76–80 % in prefill (≈860 new tokens + 2.2 slabs per request), decode 17–20 %; 12 GB cache swaps the neighbours after ~10 min (knobs: cache 6 GB, reserve 1024); 16 episodes gain nothing; GPU throttles ×1.5–1.85 after any 15-min run. Chain-aware checkpoints for absorbed entries (`QWEN_PROMPT_CACHE_CHAIN_MARKS`/`_CHAIN_TAIL`, 11K entry 1012 → 669 MB) + eviction order (waiting-queue entries last, stale LRU first, else MRU; `QWEN_PROMPT_CACHE_STALE_S`), 3 review rounds (`reviews/chain_evict*.md`), GPU gate hit == cold 34/34. Ragged decode-attention kernel `src/worker/rattn.py` built and reviewed (B=16 step −12 %, B=8 −3.5 %) but not integrated: decode is not the limiter here. Packed/varlen prefill: no-go (`design/packed_prefill.md`, ≤ 6 % of prefill time).
- [x] Agentic follow-ups (2026-10-17, `docs/perf/2026-10-17/`): reply KV kept in the cache (`QWEN_PROMPT_CACHE_REPLY=1` default; −21 % prefilled tokens, +6.5 % requests/min; batched-decode numerics class, `0` = bit-exact), store on cancel mid-prefill (a retry resumes at the last slab end), chain checkpoint policy for fresh entries ≥ `QWEN_PROMPT_CACHE_CHAIN_FRESH_TOKENS` (50K MISS entry 2280 → 2035 MB), pfqmm mixed last tile. Measured: determinism costs −11 % at `QWEN_MAX_BATCH=2` (byte-identical replies; B=1 −22 %); merging the 1–8-token slabs ≈ +2 % requests/min (not done, sketch in `slabs.md`).
- [x] Log-probabilities (2026-10-22, `docs/perf/2026-10-21/`): `logprobs`/`top_logprobs` on generated tokens, `prompt_logprobs` teacher forcing in the prefill (chunked lm_head), `max_tokens 0`, `prompt_cache` off/read, assistant-message spans for prompt attribution; two review rounds (`reviews/logprobs.md`), CPU tests `tests/test_logprobs.py`. Real-model check 2026-10-22 05:14 (`scripts/perf/logprobs/check_teacher_forcing.py --n 5` on the AppWorld traces, 7d95c0f, 9B, MAX_BATCH=2, REPLY=0; `logprobs_check_real.json`): generation with the flags off byte-equal to the recorded calls and to the logprobs run (5/5); |Σ teacher-forced − Σ generation| 2.5e-5 … 0.019 nat over 23–50 tokens (prefill-vs-decode rounding); hit == cold values (5/5, 0.2–0.8 s on 9.5–12.4K after a cold 28–38 s); every prompt position scored cold. Open LOWs: `bytes` lossy for partial-UTF-8 tokens (send raw bytes from the worker), per-row top-k argpartition at B ≥ 2 (stack like `sample_rows`), span-count mismatch only logged (a flag in the response), "read" rows that miss are never cascade-grouped, a cancel after the last slab of a `max_tokens 0` request still returns `length`. For attribution runs raise the baseline's checkpoints (`QWEN_PROMPT_CACHE_CHAIN_FRESH_TOKENS=0`, `QWEN_PROMPT_CACHE_CKPTS` ≥ 24): the fresh-entry chain policy keeps few strides, so a variant diverging mid-trace resumes far back.
- [ ] Slab merge window: skip a message cut within 16 tokens of the resume point / prompt end when the reply-KV entry covers it (≈ +2 % requests/min, −0.3…0.7 s TTFT on 60 % of hits; `slabs.md`).
- [ ] Eviction order vs live conversations: the 6 GB soft cap evicted 3 live 15–28K conversations per 10-min B=16 replay (capacity misses); a cap sized to the active set, or evicting by "cost to re-prefill ÷ time to next turn", would avoid them.
- [ ] rattn phase 3 (if a load runs 12–16 rows): integrate behind `QWEN_RATTN=0` with the agree gate; first 13 rows per launch, input validation, B=16 A/B over ≥ 3 rounds, 1K/4K numbers (`reviews/rattn.md`).
- [ ] Eviction staleness threshold counts cache entries, not active conversations: with fewer entries than conversations the order degrades to LRU (`chain_evict_gpu.md`); estimate the active set (distinct entries touched per window) instead.
- [ ] Agentic prefill: fewer slabs per request (message-boundary cuts split even a 400-token suffix into ~2.2 slabs; each slab syncs, checkpoints, and waits for a decode step), and the GEMM rate of short slabs (74 % of a 432-token slab at 7.5–8 TFLOPS vs 9.0 for pfqmm on 2048 rows). Short-slab GEMMs: the per-row rate on full 64-row tiles is flat from M = 128 to 2048; the mixed last tile (2026-10-17, above) closed the dispatch gap, other tiles gave nothing.
- [ ] Prompt cache, next: idle-time warm prefill of the next turn (N2), fast lane for one-slab prefills behind a long one (N3), deferred store for > 1 GB prompts (N5).
- [ ] Piggyback decode on prefill slabs (append the B decode rows to the slab forward; varlen GDN) — removes the prefill stalls that cap the gain at 256-token answers.
- [x] Multi-row 8-bit matmul for batched decode (`src/worker/mrqmm.py`, `QWEN_MRQMM=1`): 9B decode step 86 → 34 ms at B=8, 93 → 52 ms at B=16 (same-process A/B); gateway c=8 52 → 93 tok/s. Tests: `uv run --group dev pytest -q tests/test_mrqmm.py` (GPU; `MRQMM_REAL_WEIGHTS=1` adds the real 9B shapes).
- [ ] 4-bit multi-row kernel for the 4-bit 27B (`QWEN_MRQMM4`, default 0, self-tested at load) — dispatch done 2026-11-15, GPU unit tests pass on synthetic 27B shapes; open: `scripts/perf/dflash2/gate_mrqmm4.sh` steps 2–6 (real weights, decode step A/B, DFlash A/B vs 5-bit), then the default.
- [ ] 5-bit multi-row kernel for the 27B — kernel done 2026-11-10 (`QWEN_MRQMM5=1`, default 0: 8 rows ×1.61 of a solo row vs stock ×4.5; DFlash2 ×1.77 / ×1.41 with thinking, `docs/perf/2026-11-10/dflash2_27b.md`); open: gate the batched decode B = 3..16 on the full 27B (teacher-forced top-1 / KL, speed), then the default. Was: (mrqmm is 8-bit only; the 27B's 5-bit linears cost ×1.46 at M=2 and ×4.1–4.3 at M ≥ 6 with stock MLX, so B=3–6 buys almost nothing). Same scheme: a 5-bit row of 64 k is 40 bytes, so the A fragment load and unpack change; 6-bit for the 35B lm_head likewise.
- [ ] Worker step vs microbench gap with mrqmm: steady-state B=8 ~51 ms/step and B=16 ~76–110 ms in the worker log vs 34 / 52 ms in the design microbench (the GPU no longer hides the per-row attention / sampling kernels and host work). Profile before the next kernel.
- [ ] mrqmm at 16 rows is MMA-bound (46 ms of linears vs 33 at 8): the remaining lever there is fewer MMAs (e.g. B=9..12 in an MB=2 tile pays for 16).
- [ ] `QWEN_DRAFT=auto` on the 27B (2026-11-17, `docs/perf/2026-11-17/auto_gate.md`): the rule as shipped holds 0.97 of the best single setting in 1 of 5 greedy cells (0.91–0.98), 2 of 5 at T 0.6 (0.92–1.01), 2 of 2 on q8 KV; the floor 4 of 4. Open: (1) the head is not sampled while DFlash runs — a shadow of its first draft (needs the head's catch-up per round) or a periodic short trial; (2) a class prior for DFlash's tokens per round (the first code request of a class), arms that tie under sampling (English: the request is split, 0.95), 80K context; (3) per-class keep rates mix code and prose requests; (4) verify blocks of 3–5 rows cost ×1.48–1.55 of a step (the matrix kernel's fixed work per weight): a kernel that scales with rows below 8 is what would lift the head past ×1.3 on prose.

- [ ] `QWEN_DRAFT=auto` on the 9B (2026-11-18, `docs/perf/2026-11-18/auto_gate_9b.md`): main's rule 1 of 6 cells at 0.97 (0.755–1.033); behind the head alone on prose. Next: (1) merge the parts of branch integ2 that paid (sampled code 0.755 → 0.992 at 1024 tokens) after the 27B gate; (2) the fixed per-request cost on prose: skip DFlash's start rounds when the class prior says prose, bound the shadow drafts; (3) why `auto`'s head rounds keep fewer tokens per ms than the fixed head's (`scripts/perf/mtp/auto_tax.py` on a new trace).
- [x] spec-prefill (branch spec-prefill 0918548 / 31ac3d8, ported in integ3 afb5fbc): the drafters' last window deferred behind the first token, exact. On integ3's base (9B, 2026-11-19, `docs/perf/2026-11-19/spec_prefill_integ3.md`) `auto`'s TTFT 1.02–1.06 → 0.98–1.04 × plain cold, hits 1.28–1.40 → 0.93–1.07. Left: the 27B's TTFT is not measured; the 8K hit (1.07, per-round ratios 0.97–1.08) needs more rounds.
- [ ] `QWEN_DRAFT=auto`, the arm rule (2026-11-19, `docs/perf/2026-11-19/auto_arms.md`): integ3's rule (this branch) 2 + 2 of 10 27B cells, 1 of 6 at 1024 tokens on the 9B; the revisions on branches auto-arms (f35a645) and auto-arms2 (f6c865e) do not clearly pass (27B up to 2 + 4, 9B 3 of 6 with a class state per variant, short 0–1 of 6) and stay unmerged. Next, in this order: (1) the head's own depth rule on greedy 9B prose: 0.903–0.905 of one fixed draft in the last run (0.94–1.03 in others), which caps `auto` there whatever the arm rule does; find why it varies run to run and make it hold ≥ 0.98 of the best fixed depth; (2) the 27B code miss under `auto` (0.85–0.94 of DFlash under every rule; the replay of the arm choice predicts 0.95–1.00): why `auto`'s DFlash rounds take 148–155 ms against 136–149 alone, in one process with `QWEN_SPEC_PROF`; (3) bring `ab_mtp.py --own-state` (auto-arms d2101ed) and `arms_sim.py` (auto-arms2) to the tools; (4) only then another arm rule, gated with ≥ 4 requests per cell, per-variant state, and the old rule in the same session.
- [ ] The repeated 32K code prompt under `auto` missed the prompt cache in the 9B benchmark (cached 0, 84 s) while plain hit: find why (eviction under the drafters' memory?).
- [ ] Cache-hit TTFT on the 9B: 0.11 s plain against llama.cpp's 0.04 s at 2K; profile where the 70 ms go.
- [ ] KV for the 9B at long context: q8 + fp16 tail of 1024 (×0.23–0.34 of q8's KL, emulated) and K8 / V6 + rotation + tail (15 KiB/token) need a kernel and a speed A/B before any change; 6-bit fails at 32K.

## Open / later
- **Closing the gaps, far future (owner, 2026-11-21: "later"; nothing of this is scheduled).** Where the
  2026-11 benchmarks leave this server level with or behind the others, beyond the items listed above
  (the arm rule, cache-hit time to first token):
  - `auto` on Russian prose at long context: ×0.99 of our own plain decode at 32K on the 9B
    ([docs/perf/2026-11-18/decode_9b_bench.md](docs/perf/2026-11-18/decode_9b_bench.md)).
  - Speculation runs only for a lone row: a load with 3 concurrent requests gets nothing from the
    drafters ([docs/drafters.md](docs/drafters.md)). Paper estimate of 2026-11-29: a head round at depth 1
    per row beats plain batched steps at B = 2–4 in every class (×1.04–1.67), deeper only on code. The one
    GPU job that settles it: in one process, interleaved, a 9B head round for B = 2, 3, 4 rows at depth
    1 and 2 against a B-row plain step at 2K
    ([docs/perf/2026-11-29/spec_ceiling.md](docs/perf/2026-11-29/spec_ceiling.md#4-several-rows-paper-estimate-e)).
  - The arm rule, after the replay of 2026-11-29: do not build a per-round predictor for a lone row (a
    perfect one is worth ×1.24 median, a causal one gets 0–5 % of that). If `auto` is revisited: one
    static choice per content class from a cost table, and the work goes into telling code from prose
    early (detection over the first 64 tokens replays at 0.69–0.81 on code); code first, where every
    rule misses on the 27B (0.85–0.94 measured).
  - Roofs ([docs/perf/2026-11-29/roofs.md](docs/perf/2026-11-29/roofs.md)): one-row decode and short
    prefill are at the hardware limit. What is left, by size: the 27B's long-context prefill attention
    (inferred at half the 9B's rate: profile it on the stand's settings first), the cause of the 27B's
    slowdown within a session (a long plain decode with the GPU clock and power logged), 16-row batched
    decode on the 9B, long-context attention in the 9B's prefill and the 27B's q8 decode. The report
    lists seven "not measured" items, each with the GPU job that settles it.
  - Memory of the 27B at long context: the prompt cache fills the whole budget, so the process peaks at
    the wired limit whatever one dialogue needs (stand note of 2026-11-20: limit 22 → peak 21.5–22.1 GB
    at 40K); a cap sized to the live dialogue, and a measured prefill reserve without drafters.
  - Coverage of the comparison: Ollama and LM Studio were not measured, the others are pinned to their
    mid-November versions; rerun the matrix when they move.
  - Other architectures: the fast paths are written for `qwen3_5` (see "PRIORITY: Qwen4").
- TLS + auth on the public API if exposed beyond localhost.
- **Case B**: Windows + another model as a second gRPC worker behind the SAME gateway; inference Dockerizable there via WSL2 + CUDA. Reuses proto, gateway, metrics, Grafana unchanged.

---

# qwen CLI (done-ish)
- [ ] (opt) hide/strip `<think>…</think>` from output when thinking is on (will be moot once gateway exists).

# asr-server (built; weights downloaded; not run live)
- [ ] **End-to-end mic run** — verify the two `# VERIFY` spots: parakeet `_iter_sentences`, diart `itertracks`. Confirm real Frame stream.
- [ ] Run the **Rust client** vs the protobuf server (`--port 8003`, no `--json`).
- [ ] **DeepFilterNet** capture frontend (denoise 48k→16k).
- [ ] (opt) overlap-aware `segmentation-3.0` + `wespeaker` for hard audio.

# ✅ Done
- Downloaded + SHA256-verified Qwen (4/4 shards) over a slow link; inference ~59 tok/s.
- `chat.py`: streaming, `--image` vision, `--enable-thinking` (default off), `--max-tokens`, `--temp`.
- asr-server: deps pinned (torch 2.4.1, hub<1.0, matplotlib≥3.8), warnings silenced, all weights fetched.
- Download recipe in README + memory; proxy-scheme gotcha noted.
