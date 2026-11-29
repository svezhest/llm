# Speculation on a lone row: what a perfect per-round choice could gain, what a predictor can get, and the speed-up formula (9B and 27B)

An offline analysis, CPU only, of the per-round traces recorded in the gate runs of 2026-11-19
([auto_arms.md](../2026-11-19/auto_arms.md)): nothing was run on the GPU for this report. Tool:
`scripts/perf/mtp/oracle_sim.py` (new, with `test_oracle_sim.py`), plus `arms_sim.py` brought over unchanged
from branch auto-arms2 (its cost fit and its replay of today's rule). Labels: [M] measured in those
runs, [D] derived from their traces by replay, [E] an estimate from step costs in the docs.

## Summary

- **(i) Gain available from a perfect per-round choice.** With hindsight on every round's outcome, the
  arm alone (DFlash, the head as `auto` runs it, or a plain step) gives ×1.00–1.35 of the best fixed variant
  per cell (median ×1.15). Choosing the arm and the head's depth gives ×1.06–1.42 (median ×1.24): 9B code
  ×1.34, English ×1.21, Russian ×1.15; 27B code ×1.24, English ×1.34, Russian ×1.20. Adding a DFlash block
  cut to the right length gives ×1.09–1.47 (median ×1.26). The arm + depth and the full ceilings exceed
  the replay's ±0.03 noise in every cell, the arm alone in 49 of 50 [D]. Nearly all of this gain comes from replacing rounds that will keep nothing or little with a plain
  step or a shorter draft. That needs the outcome of the next round, which nothing causal has.
- **(ii) What a causal policy captures.** Knowing the best fixed variant for each coming 64-token window
  is worth only ×0.98–1.09 (median ×1.008; 9 of 50 cells above 1.03), and for 16-token windows ×1.04 [D].
  The keep rate of consecutive rounds is almost uncorrelated on prose (lag-1 autocorrelation −0.04…0.04
  median) and only weakly correlated on code (0.06–0.35). A history-driven per-round predictor therefore
  loses: the EWMA cost-table policy reaches 0.925 of the best fixed variant (median), and 0.952 when it
  starts from the class's keep rates. That is below `auto` as measured (0.969) and below today's rule
  replayed (0.947). The head's own confidence is well calibrated, but a cost-table depth rule driven by it
  reaches 0.97–1.05 of the best fixed depth per text, against ×1.18–1.25 for the per-position oracle (9B
  probe). DFlash's confidence-cut block was measured at 0.992 on 2026-11-18. In short, a causal policy
  captures about 0–5 % of the 15–40 % ceiling [D].
- **(iii) Is the 0.97 gate reachable?** Yes, but by choosing per class, not per round. One static choice
  per content class from the cost table (the class's keep rates per draft position × the measured round
  times, no learning inside the request) replays at median 0.998 and is ≥ 0.97 in 47 of 50 cells (worst
  0.942, 27B English). It needs the content class (code / English / Russian), which the server does not
  know: the worker's class state is keyed by context size, sampling and thinking. Detecting the class over
  the first 64 tokens and then committing reaches only median 0.962 (16 of 50 cells), worst on code
  (9B 0.81, 27B 0.69), where 64 tokens with few DFlash probes misjudge. What limits the gate is telling the
  class apart early, not the per-round decision. Loading both drafters costs 0.14–0.40 % of a request [D].
- **(iv) 2–4 rows.** On paper, a head round at depth 1 for each of B = 2–4 rows would beat B plain rows in
  every class: ×1.04–1.67 depending on the step-cost curve and on whether the head's own work is shared
  across rows. Depth 2–3 pays only on code, or with the head's work shared [E]. This must be measured
  before anyone builds it (see §4).
- **(v) Recommendation.** Do not build a per-round predictor (EAGLE-4 / DSpark style) for a lone row
  with these two drafters. The ceiling is real but rests on information the traces show is not
  predictable from history or from the drafters' confidences. If the `auto` rule is revisited, build a
  static cost-table choice per content class, and spend the effort on telling code from prose within
  the first tokens (code first: that is where every rule misses, 27B code 0.85–0.94 measured). The
  larger untested lever is speculation for 2–4 rows (§4).

The full traces (`speed[*].trace`, `speed[*].times`, about 31 MB for the nine runs) are not in the repo.
`docs/perf/2026-11-19/raw/arms*/` holds the same runs without them. Every number here is reproducible from
the traces by the commands in [Reproduce](#reproduce).

## Data

Nine runs of `ab_mtp.py --trace` from 2026-11-19 (iteration 1 = `arms/`, iteration 2 = `arms2/`): 9B at
1024 tokens (three runs: shared state, per-variant state, iteration 2 per-variant), 9B short at 256
tokens (two runs), and 27B greedy and T 0.6 at 256 tokens (two runs each). That makes 50 (run, cell)
pairs, 150 requests. Models and settings are those of auto_arms.md. Fixed variants with traces:
`dflash`, the head with a fixed draft count (9B `mtp1+q`, `mtp3+q`; 27B `mtp2+q`), the head with its depth
rule (`mtp0+q`), and `auto`. The head-confidence probe is `accept_probe.py`'s JSON for the 9B 8-bit head
(`mtp_head9b/accept.json`, not in the repo; its tables are
[../2026-11-18/raw/mtp_head9b/tables.md](../2026-11-18/raw/mtp_head9b/tables.md)): 320 positions per
text, the three 2K prompts of the gate plus two short prose prompts, greedy and sampled.

Two properties of the data matter for every table below:

- **A greedy cell repeats one text.** Its 2–4 requests are token-for-token identical (the text is
  deterministic), so they differ only in timing. A sampled cell has one text per request (draws keyed by
  seed + position), and the same texts recur in every run. Medians over a greedy cell's requests
  therefore measure timing noise, not text variety. A class state carried from one request to the next
  carries knowledge of the very same text.
- **The variants' texts part only late.** Against DFlash's text, the head's text diverges after
  position 255 (27B, median; minimum 152) and after 255–1023 on the 9B (minimum 53, `mtp0+q` on one prose
  cell). Before that point, all variants' rounds are anchored on the same text [D, `--divergence`].

**Cost model** (per run and cell, as arms_sim's: the GPU's drift is removed). Every recorded round costs
the median of its kind over the cell's fixed variants after the first round of a request: DFlash by
block, the head by draft count (pooled over the head variants; missing depths come from the run, then
interpolated). The first round adds that request's own first-round extra. A plain step inside the loop
and the head's catch-up after plain steps come from a fit of the head's plain bursts (9B: b = 26.4–29.2
ms, a = 3–32 ms, a noisy fit of 7–26 bursts; 27B: too few bursts, so b = the plain step and a = 0). From
the run's `auto` requests (`arms_sim.costs`) come: X, the other drafter's deferred prefill share (13–39
ms); the DFlash drafter's block (its shadow cost: 9B 15–26 ms, 27B 21–25 ms); and the head's catch-up
after DFlash rounds (1.4–5.5 ms). Each oracle and policy is compared with the best fixed variant **under the same cost model**.
"auto measured" is the run's own `auto` from its recorded round times. arms_sim's calibration on these
runs puts a replayed cell within ±0.03 of the GPU typically, up to 0.08.

## 1. The formula check

For each cell and fixed variant: α_k = P(draft k kept | drafts before it kept), from the drafted rounds
(rounds after the first; DFlash blocks cut at the end of the request excluded). τ = 1 + Σ_k Π_{j≤k} α_j.
c = the mean round time of the variant's depth in plain steps (the cell's plain requests, pooled).
S = τ / c. The textbook variant S_tb keeps τ but prices the verify at one plain step, c_tb = 1 + draft
cost / step. The draft cost is the DFlash drafter's block (its fitted shadow cost) or, for the head, d
drafts at 5.1 ms (9B) / 7.0 ms (27B), the synced per-draft cost of the head probes
(`mtp_head9b`; [mtp_head.md](../2026-11-16/mtp_head.md)). V/P = (round − drafts) / step is then the
verify's own cost.

Greedy cells, medians over the runs (sampled cells, every run and every variant: `raw/formula.csv`,
`raw/oracle_sim.txt` "formula check") [D]:

| model, cell | variant | α_1 … α_k (one run) | τ | c | V/P | S_tb | S = τ/c | measured |
|---|---|---|---|---|---|---|---|---|
| 9B code 2K/1024 | dflash | .82 .80 .70 .80 .81 .76 .74 | 4.01 | 2.27 | 1.45 | 2.21 | 1.77 | 1.74 |
| | mtp1+q | .85 | 1.85 | 1.29 | 1.12 | 1.58 | 1.44 | 1.42 |
| | mtp3+q | .85 .80 .67 | 2.98 | 1.87 | 1.36 | 1.97 | 1.60 | 1.58 |
| 9B English 2K/1024 | dflash | .63 .48 .43 .31 .42 .50 .50 | 2.12 | 2.25 | 1.45 | 1.17 | 0.94 | 0.93 |
| | mtp1+q | .63 | 1.63 | 1.28 | 1.11 | 1.40 | 1.28 | 1.27 |
| | mtp3+q | .66 .54 .46 | 2.18 | 1.89 | 1.37 | 1.44 | 1.16 | 1.15 |
| 9B Russian 2K/1024 | dflash | .45 .28 .29 .30 .43 .00 | 1.63 | 2.28 | 1.46 | 0.90 | 0.72 | 0.71 |
| | mtp1+q | .70 | 1.70 | 1.28 | 1.12 | 1.45 | 1.33 | 1.32 |
| | mtp3+q | .67 .54 .45 | 2.19 | 1.88 | 1.36 | 1.44 | 1.16 | 1.15 |
| 27B code 2K | dflash | .86 .82 .86 .87 .89 .79 .90 | 4.88 | 2.36 | 1.97 | 3.52 | 2.07 | 2.00 |
| | mtp2+q | .93 .86 | 2.72 | 1.94 | 1.70 | 2.21 | 1.41 | 1.37 |
| 27B English 2K | dflash | .83 .65 .72 .45 .64 .44 .50 | 3.11 | 2.36 | 1.98 | 2.25 | 1.32 | 1.29 |
| | mtp2+q | .81 .65 | 2.33 | 1.94 | 1.71 | 1.90 | 1.20 | 1.17 |
| 27B Russian 2K | dflash | .59 .39 .27 .13 … | 1.90 | 2.35 | 1.97 | 1.37 | 0.81 | 0.80 |
| | mtp2+q | .75 .57 | 2.18 | 1.96 | 1.73 | 1.77 | 1.11 | 1.09 |

- **The formula explains the measurement once the verify is priced as measured.** τ / c is within
  1–2 % of the measured speed-up on the 9B's 1024-token requests and within 0.5–5 % on 256 tokens. τ equals
  the mean tokens per drafted round to 1 % (it is the same quantity, apart from the cut at the end).
- **The textbook formula does not.** A verify is not one step. On the 9B it costs 1.01–1.13 steps for 2
  rows (the head at depth 1), 1.18–1.41 for 4 rows (depth 3) and 1.39–1.73 for DFlash's 8 rows. On the 27B
  it costs 1.70–1.78 for 3 rows and 1.84–2.06 for 8 rows. These are ranges over all runs and cells, under
  the stated draft costs; a fixed draft cost in ms over steps that drift between runs spreads them by
  about ±10 %. The head's values include its own verify-side work and host gaps. So S_tb overstates DFlash by ×1.25 (9B code)
  to ×1.76 (27B code), and the head by ×1.1–1.6. The per-position keep rates are not geometric: on code
  DFlash's α_k stays flat or rises along the block (0.78 → 0.88 at T 0.6), and on prose it falls. A
  single-α formula misprices both.
- **What lies between S and the measurement, from the traces** (medians per cell over the runs):
  - first-round extras: 0.2–0.7 % of a 1024-token request and 0.1–2.7 % of a 256-token one; DFlash's is
    the largest, 1.7 % (27B code) and 2.7 % (9B code, 256);
  - time outside the rounds (host work between rounds): 0.2–0.4 % on short prompts, 0.5–1.0 % on the 9B's
    1024-token 2K requests, 1–3.4 % on its 256-token 2K ones and 2–3.3 % on 27B 2K cells;
  - plain bursts: none in the fixed-depth variants; 2–6 % of the time of `mtp0+q` on 9B prose and 3.4 % on
    27B short English; inside `auto`, 0–9.7 % (27B short Russian);
  - shadow drafts (only in `auto`): 0.2–1.0 % of the time;
  - lookup rounds (only in `auto`): 0.1–2.1 % of its tokens, not replayed.
- **Break-even** follows directly: DFlash beats the head where τ_D / c_D > τ_H / c_H. On the 9B,
  c_D ≈ 2.25 against 1.28 for one head draft, so DFlash needs τ_D ≳ 1.76 τ_H(1). That is code only; English
  (2.12 against 1.63) misses.

## 2. Oracle ceilings on the recorded rounds

Each oracle is a dynamic program over text positions: the minimum total time from position p to the end
of the request. The state is the last arm (for switch costs) and whether DFlash has drafted yet (for its
deferred first-draft cost). At each position the options are a plain step (one token, always exact) and
the recorded rounds:

- *aligned*: each arm's first recorded round anchored at or after p, as arms_sim aligns them. This bound
  is optimistic: hindsight can pick lucky rounds.
- *exact* (`=`): only rounds anchored exactly at p, with gaps closed by plain steps. This bound is
  conservative. The two differ by 0–5 %, so the ceilings below do not depend on the alignment.

A round drafted with d drafts that kept k tells what any depth j ≤ d keeps: min(k, j). Configurations:

- **arm**: DFlash's block, the head arm as `auto` runs it (`mtp0+q`'s rounds), or a plain step.
- **depth**: the head alone, at the best depth per round (every head variant's rounds, truncated).
- **full**: arm and depth together.
- **block A / B / C**: DFlash alone with its block cut to the best k drafts. The drafter's pass is paid
  whole. The verify of k + 1 rows costs:
  - A: flat in k (the full block's cost);
  - B: linear from a plain step to the full block;
  - C: the cost by rows from this cell's own rounds (the head's rounds less their drafts give 2–5 rows,
    DFlash's round less its block gives 8 rows, linear between).
  The cost-versus-k curve of a DFlash verify is not measured. C is the best estimate the traces support;
  A and B bracket it.
- **allC**: full plus block C.
- **win16 / win64**: hindsight per window. For each window of 16 or 64 tokens, the fixed variant that
  covers it fastest.

Modelled switch costs: the head's catch-up after DFlash (`catch`) and after plain steps (`a`); DFlash's
deferred first-draft cost when it first drafts after the head started; X once when both drafters are
loaded.

Not modelled:
- DFlash's context feed after long head or plain stretches (measured as nothing on 2026-11-19);
- the head's chained-entry state after other arms' rounds (its rounds are those of the head alone);
- lookup rounds;
- round-time variance beyond the medians.

Every value is a ratio to the cell's best fixed variant under the same cost model, as the median over
the runs [D]. Greedy cells first, then T 0.6 (`@s`):

| model | cell | runs | best fixed | auto measured | arm | arm = | depth | full | allC | block A | block C | win16 | win64 | pred_class | pred_commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9B | code 2K/1024 | 3 | dflash | 0.967 | 1.248 | 1.220 | 1.143 | 1.346 | 1.395 | 1.159 | 1.251 | 1.114 | 1.045 | 0.999 | 0.837 |
| 9B | English 2K/1024 | 3 | mtp0+q / mtp1+q | 0.987 | 1.127 | 1.096 | 1.190 | 1.227 | 1.242 | 0.975 | 1.071 | 1.038 | 1.013 | 1.012 | 0.992 |
| 9B | Russian 2K/1024 | 3 | mtp1+q | 0.953 | 1.034 | 1.024 | 1.160 | 1.167 | 1.176 | 0.867 | 0.920 | 1.047 | 1.007 | 0.982 | 0.966 |
| 9B | short English/256 | 2 | mtp1+q | 0.973 | 1.079 | 1.078 | 1.045 | 1.089 | 1.151 | 0.961 | 1.067 | 1.004 | 1.003 | 0.991 | 0.960 |
| 9B | short Russian/256 | 2 | mtp1+q | 0.962 | 1.060 | 1.060 | 1.055 | 1.069 | 1.097 | 0.893 | 0.960 | 0.998 | 0.998 | 0.998 | 0.966 |
| 9B | code 2K/256 | 2 | dflash | 0.981 | 1.272 | 1.237 | 1.117 | 1.325 | 1.372 | 1.172 | 1.288 | 1.044 | 1.047 | 1.003 | 0.945 |
| 27B | code 2K | 2 | dflash | 0.931 | 1.194 | 1.142 | 0.976 | 1.228 | 1.253 | 1.122 | 1.193 | 1.009 | 0.986 | 0.997 | 0.745 |
| 27B | English 2K | 2 | mtp0+q | 0.946 | 1.293 | 1.255 | 1.239 | 1.368 | 1.423 | 1.156 | 1.298 | 1.069 | 1.013 | 0.967 | 0.910 |
| 27B | Russian 2K | 2 | mtp0+q | 1.012 | 1.127 | 1.123 | 1.184 | 1.197 | 1.221 | 0.940 | 1.047 | 1.021 | 1.006 | 1.013 | 0.972 |
| 27B | short English | 2 | mtp0+q | 0.990 | 1.234 | 1.218 | 1.192 | 1.284 | 1.338 | 1.095 | 1.236 | 1.028 | 0.998 | 1.013 | 0.961 |
| 27B | short Russian | 2 | mtp0+q | 0.956 | 1.132 | 1.126 | 1.148 | 1.169 | 1.201 | 0.925 | 1.021 | 0.996 | 0.998 | 0.996 | 0.948 |
| 9B | code@s 2K/1024 | 3 | dflash | 0.984 | 1.298 | 1.250 | 1.144 | 1.356 | 1.380 | 1.182 | 1.235 | 1.099 | 1.049 | 0.999 | 0.993 |
| 9B | English@s 2K/1024 | 3 | mtp0+q / mtp1+q | 0.980 | 1.125 | 1.113 | 1.254 | 1.266 | 1.289 | 0.968 | 1.058 | 1.067 | 1.024 | 0.994 | 0.976 |
| 9B | Russian@s 2K/1024 | 3 | mtp1+q | 0.969 | 1.061 | 1.060 | 1.222 | 1.220 | 1.246 | 0.866 | 0.924 | 1.064 | 1.016 | 1.005 | 0.986 |
| 9B | short English@s/256 | 2 | mtp1+q | 0.957 | 1.142 | 1.125 | 1.081 | 1.143 | 1.212 | 1.020 | 1.117 | 1.019 | 1.000 | 0.995 | 0.954 |
| 9B | short Russian@s/256 | 2 | mtp1+q | 0.948 | 1.073 | 1.062 | 1.063 | 1.079 | 1.102 | 0.901 | 0.959 | 1.004 | 1.001 | 0.998 | 0.925 |
| 9B | code@s 2K/256 | 2 | dflash | 0.936 | 1.303 | 1.291 | 1.064 | 1.329 | 1.379 | 1.213 | 1.302 | 1.093 | 1.016 | 1.012 | 0.922 |
| 27B | code@s 2K | 2 | dflash | 0.870 | 1.218 | 1.163 | 1.030 | 1.250 | 1.277 | 1.140 | 1.225 | 1.029 | 1.015 | 0.990 | 0.888 |
| 27B | English@s 2K | 2 | mtp0+q | 0.994 | 1.321 | 1.313 | 1.258 | 1.398 | 1.451 | 1.213 | 1.353 | 1.095 | 1.008 | 0.967 | 0.945 |
| 27B | Russian@s 2K | 2 | mtp0+q | 0.970 | 1.140 | 1.136 | 1.174 | 1.197 | 1.223 | 0.950 | 1.072 | 1.019 | 1.001 | 0.995 | 0.957 |
| 27B | short English@s | 2 | mtp0+q | 0.980 | 1.274 | 1.261 | 1.177 | 1.311 | 1.413 | 1.150 | 1.339 | 1.042 | 1.008 | 1.007 | 0.987 |
| 27B | short Russian@s | 2 | mtp0+q | 0.979 | 1.161 | 1.157 | 1.186 | 1.216 | 1.239 | 0.967 | 1.071 | 1.007 | 0.998 | 0.995 | 0.966 |

Over all 50 (run, cell) pairs (`raw/oracle_sim.txt`, "all cells") [D]:

| | median | worst | best | cells > 1.03 (beyond the noise) | cells ≥ 0.97 |
|---|---|---|---|---|---|
| auto, measured | 0.969 | 0.835 | 1.032 | 1 | 24 |
| arm rule's ceiling (the faster of DFlash and `mtp0+q`) | 1.000 | 0.876 | 1.000 | 0 | 43 |
| arm oracle (aligned / exact) | 1.151 / 1.136 | 1.002 / 0.991 | 1.349 / 1.320 | 49 / 48 | 50 |
| depth oracle (head alone) | 1.155 | 0.961 | 1.291 | 46 | 49 |
| arm + depth oracle (aligned / exact) | 1.238 / 1.221 | 1.061 | 1.418 / 1.412 | 50 | 50 |
| DFlash block oracle A / B / C | 0.987 / 1.162 / 1.117 | 0.827 / 0.894 / 0.882 | 1.242 / 1.540 / 1.373 | 24 / 40 / 37 | 28 / 43 / 43 |
| everything (allC) | 1.255 | 1.087 | 1.466 | 50 | 50 |
| window oracle, 16 / 64 tokens | 1.037 / 1.008 | 0.996 / 0.984 | 1.179 / 1.086 | 29 / 9 | 50 / 50 |

By model and class (medians over cells): the arm + depth oracle reaches 9B code 1.34, English 1.21,
Russian 1.15; 27B code 1.24, English 1.34, Russian 1.20.

Reading the ceilings:

- **What the per-round oracle does.** It mostly replaces rounds that keep nothing with plain steps, and
  rounds that keep little with a shorter head draft. On 9B greedy code (one run) its path is 96 DFlash
  rounds, 125 head rounds at depths 1–3 and 18 plain steps, with 91 switches. On 9B Russian it is 0
  DFlash rounds, 385 head rounds and 80 plain steps. It switches every 6–18 tokens. On 9B prose the arm
  choice alone is worth ×1.03–1.14, because DFlash's rounds are rarely the best there. On 27B prose it is
  worth ×1.13–1.32, because DFlash is close to the head. The depth choice is worth ×1.16–1.26 on 2K prose,
  ×1.05–1.08 on 9B short prose and ×1.06–1.14 on 9B code (27B code: DFlash is the best arm).
- **DFlash's block length.** A hindsight cut of the block pays only if a shorter verify is cheaper. With a
  flat verify (A) it adds nothing beyond "DFlash or a plain step": 0.83–1.24, below 1 on prose because
  there DFlash alone is the wrong arm. With C (the verify by rows as the traces give it: 2 rows ≈ 1.1
  steps, 8 rows ≈ 1.5 steps on the 9B), the bound is ×1.12 median and ×1.25–1.30 on code. With
  linear-in-k (B), it is ×1.16. A causal cut by DFlash's confidence measured 0.992 of the full block
  ([auto_gate_9b.md](../2026-11-18/auto_gate_9b.md#experiments-that-did-not-pay)).
- **Noise.** Every arm + depth and allC cell is above 1.03, so the ceiling is real per cell. The window
  oracles are not: at 64 tokens only 9 of 50 cells exceed 1.03, and at 16 tokens 29 of 50.

## 3. A realistic predictor

Five causal policies, replayed on the aligned rounds with the same cost table (none sees a round's
outcome before choosing it; definitions in `oracle_sim.py`'s docstring) [D]:

| policy | median | worst | cells ≥ 0.97 |
|---|---|---|---|
| `pred`: per-request EWMA of keep rates per draft position (neutral prior), cost-table choice of arm and depth each round, a probe of an idle drafter every 32 tokens | 0.925 | 0.718 | 3 of 50 |
| `pred_prior`: the same, starting from the class's keep rates (worth 8 rounds) | 0.952 | 0.843 | 10 of 50 |
| `pred_commit`: learn over the first 64 tokens (a probe of each drafter every 8 tokens), then keep the choice | 0.962 | 0.692 | 16 of 50 |
| `pred_class`: the class's keep rates frozen, one choice per class from the cost table, no learning | 0.998 | 0.942 | 47 of 50 |
| today's rule replayed (arms_sim, this branch's `mtp.Chooser`, `raw/arms_sim_today.txt`) | 0.947 | 0.852 | 14 of 50 |
| `auto` as measured (iteration 1 and 2 rules) | 0.969 | 0.835 | 24 of 50 |

Why adapting inside a request loses:

- **Consecutive rounds are nearly independent.** The lag-1 autocorrelation of kept drafts, medians per
  class [D, `--divergence`]:

  | model | DFlash, code | DFlash, prose | head, code | head, prose |
  |---|---|---|---|---|
  | 9B | 0.35 | 0.02 | 0.06–0.24 | 0.01–0.03 |
  | 27B | 0.12 | 0.04 | 0.11–0.29 | −0.04–0.03 |

  P(nothing kept | nothing kept last round) equals P(nothing kept) to within a few hundredths on prose. A
  rate learned from the last rounds is noise around the class mean, and acting on it costs switches,
  probes and wrong depths.
- **The regime does not move either.** Knowing the best variant for each coming 64-token window gains a
  median of ×1.008.
- **The head's confidence is calibrated but does not pay as a per-round signal.** In the 9B probe, the
  first draft's keep rate follows its confidence bin closely: 0.13 / 0.20 / 0.33 / 0.47 / 0.54 / 0.67 /
  0.78 / 0.82 / 0.92 / 0.98 for bins 0.0 … 0.9 (greedy; sampled within 0.06). The probe then compares
  three policies, each as a ratio to the best fixed depth of that text [D, `raw/probe_conf.csv`]:

  | policy | code | prose |
  |---|---|---|
  | cost-table rule: after each draft, verify the d maximising E[tokens] − λ·ms from the confidences, one more draft while its estimate pays, λ = the request's own rate | 1.03–1.05 | 0.97–1.01 |
  | stop at a confidence-product threshold (wasted drafts counted), best θ | ≤ 0.998 | ≤ 0.98 |
  | exact per-position depth oracle | 1.18–1.25 | 1.18–1.25 |

  The rule's value is choosing the right depth without knowing the class: a wrong fixed depth costs
  0.76–0.94. It captures at most about a quarter of the depth oracle.
- **What `auto` does differently.** It already is a predictor of this kind, at the class level:
  - it keeps a class state of round times and keep rates (`mtp.CLOCK`; the class is context size,
    sampling and thinking, not content);
  - it scores DFlash by shadow drafts while the head runs;
  - it probes the head while DFlash runs;
  - the head's depth comes from a per-class rule.

  `pred_class` differs from it in three ways: the class is the content class, the choice is fixed per
  class, and nothing is learnt or probed inside the request. That alone is ≥ 0.97 in 47 of 50 cells,
  against 24 measured. Its three misses are 27B English cells (0.942–0.968). There it takes depth 2–3
  where the best variant drafts 4; the 27B's depth-3 round time and its keep rates at depths 3–4 rest on
  few rounds (22–164 per run). It is in-sample here, because the class's keep
  rates come from these same texts. On a server it needs the content class from the first tokens, and
  `pred_commit` shows that 64 tokens do not suffice on code.

## 4. Several rows (paper estimate) [E]

**This section is an estimate from existing step costs; nothing was measured.** Speculation runs today
only for a lone row. For B = 2, 3, 4 rows each drafting γ head drafts, one verify of B·(γ+1) rows replaces
one step of B rows. The estimate:

speed-up = τ(γ) · T(B) / (T(B·(γ+1)) + γ · o(B))

where T(R) is the step time at R rows and τ(γ) comes from the 9B's α (`mtp3+q`, 1024-token gate, medians
over the runs). o is the head's own work per draft, calibrated so that B = 1 reproduces the lone row's
measured head rounds (1.30 / 1.64 / 1.89 plain steps at γ = 1 / 2 / 3).

| class | γ | B = 1 | B = 2 | B = 3 | B = 4 |
|---|---|---|---|---|---|
| code | 1 | 1.42 | 1.39–1.67 | 1.26–1.60 | 1.16–1.53 |
| code | 2 | 1.55 | 1.32–1.75 | 1.07–1.61 | 0.84–1.41 |
| code | 3 | 1.58 | 1.27–1.74 | 0.92–1.49 | 0.72–1.34 |
| English | 1 | 1.28 | 1.25–1.50 | 1.13–1.44 | 1.04–1.37 |
| English | 2 | 1.23 | 1.06–1.40 | 0.85–1.29 | 0.67–1.13 |
| Russian | 1 | 1.28 | 1.25–1.51 | 1.13–1.44 | 1.04–1.38 |
| Russian | 2 | 1.24 | 1.06–1.40 | 0.85–1.29 | 0.68–1.13 |

Ranges span two step-cost curves and two assumptions about the head's work (all four combinations in
`raw/oracle_sim.txt` "several rows" and `raw/rows_estimate.csv`; greedy shown, T 0.6 within 0.05).

- **Pays:** γ = 1 at B = 2–4 in every class, ×1.04 at the least favourable combination. On code γ = 2
  pays at B ≤ 3 (×1.07 at B = 3 with per-row head work), and γ = 3 at B ≥ 3 only if the head's work is
  shared.
- **Does not pay:** γ ≥ 2 on prose at B ≥ 3 with per-row head work.

Assumptions, in order of weight:
1. **T(R) for R = 2–16 rows.** The curves are the decode step by rows, scaled to the lone row's step.
   "models.md" uses 1 / 1.17 / 1.57 / 2.31 steps at R = 1 / 2 / 8 / 16 (the library-bump A/B plus
   knobs.md's 2-row block). "kernels.md" uses mrqmm's whole step, 1.17 at R = 4, 1.28 at 8, 1.95 at 16 (ctx
   1K). [roofs.md](roofs.md) cites both, 34.1–41.7 ms at B = 8.
2. **The head's work for B rows.** "Shared" assumes the head's weights are read once for all rows, a
   bandwidth-bound lm_head. "Per row" multiplies it by B.
3. **Attention.** A verify of B rows × (γ+1) queries reads B KV caches once each (the one-pass kernel). A
   decode step at R rows reads R caches, so T(R) overstates the verify's attention. That error is
   conservative and small at 2K.
4. **Rows are independent.** Each row keeps its class's α, the same γ applies to all rows, and the rows
   are not exact against plain (the batched-decode numerics class).

**The one GPU measurement that would replace this section:** in one process, interleaved, time a 9B
head round for B = 2, 3, 4 rows at γ = 1, 2 against a B-row plain step at 2K context. That means one
(B, γ+1) verify forward through mrqmm plus the head's drafts for B rows, the head's verify-side work and
the commit. The quantity is T_spec(B, γ) / T_plain(B); with the α above it settles every cell of the
table.

## Found inconsistent with the traces

1. **drafters.md and MAP.md: "DFlash and DFlash2 speed code and English up ×1.4–2."** On the 9B the
   English 2K prompt runs DFlash at ×0.87–0.95 of plain in all three 1024-token runs, and short English
   at ×0.80–0.82. On the 27B, English 2K is ×1.13–1.30 and short English ×1.01–1.08 [M, `formula.csv`,
   `meas`]. The English half of the claim does not hold at ×1.4 for either model on these prompts.
2. **drafters.md: "A 2-row verify block costs ×1.17 of a step, 3–5 rows ×1.48–1.55 … caps the head at
   about (1 + keep rate) / 1.5."** That number comes from the 27B oQ4e microbench in knobs.md. In the
   loop, the 9B's verify costs 1.01–1.13 steps for 2 rows and 1.18–1.41 for 4. The whole head round
   costs 1.19–1.30 steps at depth 1 and 1.72–1.90 at depth 3, so the 9B head's cap at depth 1 is
   (1 + keep rate) / 1.2–1.3. On the 27B, in the loop, 3 rows cost 1.70–1.78 steps, above the ×1.48 [D,
   the head's draft cost taken from the synced probes].
3. **auto_arms.md: "a cell holds 2–4 requests."** In the greedy cells these requests are one text,
   token for token, so per-cell medians over them measure timing noise only. The shared-state and
   per-variant-state runs differ in whether `auto` learns from a repeat of the same text. Sampled cells
   have one text per request, and the same texts recur in every run.
4. The arm rule's ceiling column differs by cost model. arms_sim (medians per variant over the run)
   gives 38 of 50 cells ≥ 0.97; this tool (medians per cell over the fixed variants) gives 43. Both are
   replays. The differences sit in 9B prose cells, where the two head variants are within 2 %.

## Reproduce

```sh
# TRACES = the directory holding the full traced runs (arms/, arms2/, mtp_head9b/); not in the repo
R="$TRACES/arms/gate9b/gate9b_arms_1k.json $TRACES/arms/gate9b/gate9b_arms_1k_own.json \
   $TRACES/arms2/gate9b/gate9b_arms_1k_own.json $TRACES/arms/short9b/short9b_arms.json \
   $TRACES/arms2/short9b/short9b_arms.json $TRACES/arms/gate27/mtp/gate_auto_greedy.json \
   $TRACES/arms/gate27/mtp/gate_auto_sampling.json $TRACES/arms2/gate27/mtp/gate_auto_greedy.json \
   $TRACES/arms2/gate27/mtp/gate_auto_sampling.json"
python3 scripts/perf/mtp/oracle_sim.py $R --formula --divergence --rows \
    --probe $TRACES/mtp_head9b/accept.json --out docs/perf/2026-11-29/raw > docs/perf/2026-11-29/raw/oracle_sim.txt
python3 scripts/perf/mtp/arms_sim.py $R --rule today=src/worker/qwen_worker/mtp.py \
    > docs/perf/2026-11-29/raw/arms_sim_today.txt
python3 scripts/perf/mtp/test_oracle_sim.py        # synthetic traces with hand-computed optima
```

About 10 s on the CPU. Raw outputs in `raw/`:
- `oracle_sim.txt`: every table; per (run, cell), the costs, the oracle's and the predictor's paths, the
  divergence points, X's share and the autocorrelations;
- `oracle_cells.csv`: one row per (run, cell);
- `formula.csv`: per (run, cell, variant), with α per position;
- `probe_conf.csv`: the head's confidence policies per text;
- `rows_estimate.csv`: the several-rows estimate;
- `arms_sim_today.txt`: today's rule replayed.

The runs' published JSONs (without traces) are in [../2026-11-19/raw/](../2026-11-19/raw/).
