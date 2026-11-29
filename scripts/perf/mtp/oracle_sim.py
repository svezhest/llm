#!/usr/bin/env python3
"""Ceilings of a per-round speculative policy on a lone row, from recorded rounds (ab_mtp.py --trace),
offline, no GPU: what a predictor-driven policy (choose the drafter and the draft length that maximise
tokens per ms before each round) could gain over the best fixed variant at most, and what a simple causal
one gets.

Input: ab_mtp.py --trace runs (JSON) with, per (round, cell), the fixed variants `dflash`, the head alone
(`mtp1+q`, `mtp3+q`, `mtp2+q`: a fixed draft count; `mtp0+q`: the head's own depth rule) and `auto`.
A trace row is (kind, block, kept drafts, t0, ms, positions fed, shadow drafts, emitted tokens); a round's
anchor is the count of tokens emitted before it. The texts are deterministic: a greedy cell's requests
repeat one text token for token and differ only in timing; a sampled cell has one text per request (the
draws are keyed by seed + position, the seed by the request's round), the same text in every run.

Cost model (per run and cell; the GPU's drift out as in arms_sim.py): every round costs the median over
the cell's fixed variants of its kind's rounds after a request's first (DFlash: its block; the head: its
draft count, pooled over the head variants; missing kinds from the run, then interpolated in the draft
count), a request's first round adds that request's own first-round extra (its time less the steady
median), a plain step inside the speculative loop costs `b` and the head's catch-up after plain steps `a`
(a fit of the head's plain bursts: ms = a + b * steps). From the run's `auto` requests (arms_sim.costs):
X (the other drafter's deferred prefill share, charged once when both drafters are loaded), the DFlash
drafter block (`sh0`, its shadow draft's cost), the head's catch-up after DFlash rounds (`catch`).

Oracles (dynamic programs over text positions: the minimum total ms from position p to the request's end,
state = the last arm and whether DFlash has drafted yet). At position p the options are a plain step
(1 token, always exact) and recorded rounds:
  aligned  - each arm's first recorded round anchored at or after p (arms_sim.py's alignment: right in
             distribution, not round by round; the hindsight can pick lucky rounds -> an optimistic bound);
  exact    - only rounds whose anchor is exactly p (the recorded outcome at that text position; the gap to
             the next anchor is closed by plain steps -> a conservative bound; texts of the variants part
             after a near-tie, see --divergence).
Truncation: a round drafted with d drafts and k kept tells what any depth j <= d keeps: min(k, j). Configs:
  arm      DFlash's full block + the head arm as auto runs it (mtp0+q's rounds as recorded) + plain steps;
  depth    the head alone at the best depth per round (every head variant's rounds, truncated) + plain;
  full     arm + depth: DFlash's block, the head at any depth, plain;
  blockA/B/C DFlash alone with its block cut to the best k drafts (verify of k + 1 rows) + plain, the
           drafter's block paid whole (one pass fills it), the verify's cost by rows: flat in k (A), linear
           from a plain step (k = 0) to the full block (B), or from this cell's rounds (C: the head's rounds
           less their drafts at `--draft-ms` each give 2..5 rows, DFlash's round less its block 8 rows);
  allB/C   full + blockB / blockC.
Window oracles (`win16`, `win64`, --windows): for each window of W tokens the fixed variant that covers it
fastest, with hindsight: a bound for a policy that knows the coming regime but not the next round.
Switch costs modelled: the head's catch-up after DFlash (catch) and after plain steps (a), DFlash's
first-round extra less X when it first drafts after the head started, X once. Not modelled: DFlash's
context feed after long head / plain stretches (measured as nothing for DFlash after the head), the head's
chained-entry state after other arms' rounds (its rounds are those of the head alone), lookup rounds.

Causal predictors (replayed on the aligned rounds; none sees a round's outcome before choosing it):
  pred       per request, no state from earlier requests; per arm an exponentially weighted keep rate per
             draft position (half-life `--hl` rounds of that arm, prior 0.6 worth 2 rounds); before each
             round the option with the most expected tokens per ms from the cost table (DFlash's block, the
             head at each depth, a plain step), pending switch / first costs amortised over 8 rounds, a
             drafter idle for `--explore` tokens gets one probe round;
  pred_prior the same from the cell's keep rates per position (a class state) worth 8 rounds;
  pred_class the cell's keep rates frozen: one choice per class from the cost table, no learning (needs the
             content class known; in-sample here: the class's rates come from these texts);
  pred_commit learn from neutral priors with a probe of each drafter every 8 tokens over the first 64
             tokens, then keep the choice (detect, then commit);
  pred_arm   `pred` with the head's depth fixed at its most common recorded one.
--probe (accept_probe.py's JSON): the head's confidence per draft against its keep rate, and a cost-table
depth rule driven by it, against the fixed depths and the exact per-position depth oracle.
--rows: the several-rows estimate (rows_estimate), from step costs in the docs (an estimate).

Formula check (--formula): per cell and fixed variant the keep rate per draft position alpha_k, tau = 1 +
sum_k prod_{j<=k} alpha_j, the round cost c in plain steps, S = tau / c against the measured speed-up,
and what lies between them (first-round extras, plain bursts, time outside the rounds, auto's shadows).

  python3 scripts/perf/mtp/oracle_sim.py RUN.json [RUN2.json ...] [--formula] [--divergence] [--rows]
      [--probe ACCEPT.json] [--windows 16,64] [--out DIR] [--cells A,B] [--hl 8] [--explore 32]
  (the report: docs/perf/2026-11-29/spec_ceiling.md; tests: scripts/perf/mtp/test_oracle_sim.py)
"""
import argparse
import bisect
import csv
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arms_sim import costs as auto_costs  # noqa: E402

INF = float("inf")
D_, H_, P_ = 0, 1, 2                        # the DP's "last arm" state
CONFIGS = ("arm", "depth", "full", "blockA", "blockB", "blockC", "allB", "allC")


# ---------------------------------------------------------------- traces

class Rnd:
    """One recorded round: anchor a, kind (D DFlash, H the head with drafts, B the head's plain burst,
    L lookup, P the plain arm), block bs, kept drafts, ms, emitted tokens n, shadow drafts, positions fed."""
    __slots__ = ("a", "kind", "bs", "hit", "ms", "n", "nsh", "fed")

    def __init__(self, a, kind, bs, hit, ms, n, nsh=0, fed=0):
        self.a, self.kind, self.bs, self.hit, self.ms, self.n, self.nsh, self.fed = a, kind, bs, hit, ms, n, nsh, fed


def rounds_of(trace):
    out, p = [], 0
    for x in trace:
        k = x[0]
        kind = ("H" if x[1] > 1 else "B") if k == "mtp" else {"dflash": "D", "lookup": "L", "plain": "P"}[k]
        n = len(x[7])
        out.append(Rnd(p, kind, x[1], x[2], x[4], n, len(x[6]), x[5]))
        p += n
    return out


def tokens_of(trace):
    return [t for x in trace for t in x[7]]


class Run:
    def __init__(self, path, data=None):
        d = data if data is not None else json.load(open(path))
        self.path = path
        self.label = "/".join(os.path.normpath(path).split(os.sep)[-3:]) if path else "synthetic"
        self.model = d.get("model", "?")
        self.own = bool(d.get("args", {}).get("own_state"))
        self.data = d
        self.reqs = {(o["round"], o["key"], o["variant"]): o for o in d["speed"]}
        self.R = {k: rounds_of(o["trace"]) for k, o in self.reqs.items() if o.get("trace")}
        self.keys = list(dict.fromkeys(o["key"] for o in d["speed"]))
        self.fixed = sorted({v for (_, _, v) in self.R if v not in ("auto", "plain")})
        self.heads = [v for v in self.fixed if v.startswith("mtp")]
        has_auto = any(v == "auto" for (_, _, v) in self.R)
        self.X, self.sh0, self.shb, self.catch = auto_costs(d, self.reqs) if has_auto else (0.0, 17.0, 0.0, 3.0)
        self.c_h = 7.0 if "27b" in self.model.lower() else 5.1   # (main() sets --draft-ms)
        self._cc = {}

    def rounds(self, key):
        return sorted({r for (r, k, _) in self.reqs if k == key})

    def cell(self, key):
        if key not in self._cc:
            self._cc[key] = CellCosts(self, key)
        return self._cc[key]


def _med(xs, n=5):
    return st.median(xs) if len(xs) >= n else None


class CellCosts:
    """Steady round costs (ms) of one cell; see the module docstring."""

    def __init__(self, run, key):
        sampled = key.endswith("@s")
        cell, mode, every = {}, {}, {}
        for (r, k, v), rs in run.R.items():
            if v == "auto":
                continue
            for x in rs[1:]:
                if x.kind not in "DH":
                    continue
                kind = (x.kind, x.bs)
                every.setdefault(kind, []).append(x.ms)
                if k.endswith("@s") == sampled:
                    mode.setdefault(kind, []).append(x.ms)
                if k == key:
                    cell.setdefault(kind, []).append(x.ms)
        self.src = {}

        def pick(kind):
            for name, src in (("cell", cell), ("mode", mode), ("run", every)):
                m = _med(src.get(kind, []))
                if m is not None:
                    self.src[kind] = name
                    return m
            return None
        self.D = pick(("D", 8))
        if self.D is None:                  # (a drafter of another block size)
            bs = max((b for (k, b) in every if k == "D"), default=None)
            self.D = pick(("D", bs)) if bs else None
        hd = {d: pick(("H", d + 1)) for d in range(1, 9)}
        known = sorted(d for d, m in hd.items() if m is not None)
        self.H = {}
        for d in range(1, 9):
            if hd[d] is not None:
                self.H[d] = hd[d]
            elif known:                     # interpolated / extrapolated in the draft count
                lo = [k for k in known if k < d]
                hi = [k for k in known if k > d]
                if lo and hi:
                    a, b = lo[-1], hi[0]
                    self.H[d] = hd[a] + (hd[b] - hd[a]) * (d - a) / (b - a)
                elif len(known) >= 2:
                    a, b = (known[-2], known[-1]) if lo else (known[0], known[1])
                    self.H[d] = hd[b] + (hd[b] - hd[a]) / (b - a) * (d - b)
                else:
                    self.H[d] = hd[known[0]]
                self.src[("H", d + 1)] = "interp"
        # the plain variant's step (median inter-token time) and its mean (1000 / tok/s)
        gaps, tps, wall, steps = [], [], 0.0, 0
        for r in run.rounds(key):
            o = run.reqs.get((r, key, "plain"))
            if o and o.get("times"):
                t = o["times"]
                gaps += [1000.0 * (y - x) for x, y in zip(t, t[1:])]
            if o:
                tps.append(o["tps"])
                wall += 1000.0 * (o["n"] - 1) / o["tps"]
                steps += o["n"] - 1
        self.P = st.median(gaps) if gaps else (1000.0 / st.median(tps) if tps else None)
        self.P_mean = wall / steps if steps else self.P      # pooled over the cell's plain requests
        self.plain_tps = st.median(tps) if tps else None
        # the head's plain bursts: ms = a + b * steps (the run's head variants, this mode)
        pts = [(x.n, x.ms) for (r, k, v), rs in run.R.items() if v != "auto" and k.endswith("@s") == sampled
               for x in rs[1:] if x.kind == "B"]
        ns = {n for n, _ in pts}
        if len(pts) >= 3 and len(ns) >= 2:
            n_ = sum(n for n, _ in pts) / len(pts)
            m_ = sum(m for _, m in pts) / len(pts)
            sxx = sum((n - n_) ** 2 for n, _ in pts)
            self.b = sum((n - n_) * (m - m_) for n, m in pts) / sxx
            self.a = max(0.0, m_ - self.b * n_)
            self.burst_src = f"fit of {len(pts)} bursts"
        else:
            self.b = self.P
            self.a = max(0.0, st.median([m - n * self.P for n, m in pts])) if pts else run.catch
            self.burst_src = f"plain step + {len(pts)} bursts"
        self.Dd = min(run.sh0, 0.9 * self.D) if self.D else run.sh0   # the drafter's block
        self.c_h = run.c_h                  # the head's cost per draft (a probe's)
        self.X, self.catch = run.X, run.catch

    def steady(self, x):
        """A recorded round's ms under the cost model (without a first-round extra)."""
        if x.kind == "D":
            return self.D
        if x.kind == "H":
            return self.H[x.bs - 1]
        if x.kind == "B":
            return self.a + self.b * x.n
        return x.ms                         # lookup / plain arm: as recorded

    def dblock(self, k, curve):
        """A DFlash round verifying k of its drafts (k + 1 rows): A - flat (the full block's), B - linear from a
        plain step (k = 0) to the full block, C - the verify's cost by rows from this cell's rounds (the
        head's rounds less their drafts at `c_h` each for 2..5 rows, DFlash's less its block for 8, a plain
        step for 1; linear between)."""
        if curve == "A" or k >= 7:
            return self.D
        v8 = self.D - self.Dd
        if curve == "B":
            return self.Dd + self.b + (v8 - self.b) * k / 7.0
        pts = {1: self.b, 8: v8}
        for d in range(1, 5):
            if self.src.get(("H", d + 1)) in ("cell", "mode", "run"):
                pts[d + 1] = self.H[d] - d * self.c_h
        xs = sorted(pts)
        r = k + 1
        for r0, r1 in zip(xs, xs[1:]):
            if r0 <= r <= r1:
                return self.Dd + pts[r0] + (pts[r1] - pts[r0]) * (r - r0) / (r1 - r0)
        return self.D


def first_extra(rs):
    """A request's first round less the median of its later rounds of the same kind (>= 0)."""
    if not rs:
        return 0.0
    r0 = rs[0]
    same = [x.ms for x in rs[1:] if x.kind == r0.kind and x.bs == r0.bs] or [x.ms for x in rs[1:]]
    return max(0.0, r0.ms - st.median(same)) if same else 0.0


def replay_fixed(cc, rs):
    """tok/ms of a fixed variant's request under the cost model."""
    ms = sum(cc.steady(x) for x in rs) + first_extra(rs)
    return sum(x.n for x in rs) / ms


def raw_tpms(rs):
    return sum(x.n for x in rs) / sum(x.ms for x in rs)


# ---------------------------------------------------------------- options at a position

class Arms:
    """The recorded rounds one request of a cell offers: DFlash's and each head variant's."""

    def __init__(self, run, key, rnd):
        self.D = [x for x in run.R.get((rnd, key, "dflash"), []) if x.kind == "D"]
        self.Da = [x.a for x in self.D]
        self.H = {}
        for v in run.heads:
            rs = [x for x in run.R.get((rnd, key, v), []) if x.kind == "H"]
            if rs:
                self.H[v] = (rs, [x.a for x in rs])
        toks = [sum(x.n for x in run.R[(rnd, key, v)]) for v in ["dflash"] + list(self.H)
                if (rnd, key, v) in run.R]
        self.N = min(toks) if toks else 0
        self.first = {v: first_extra(run.R.get((rnd, key, v), [])) for v in ["dflash"] + list(self.H)}

    @staticmethod
    def _at(rs, anchors, p, exact):
        i = bisect.bisect_left(anchors, p)
        if exact:
            return rs[i] if i < len(rs) and anchors[i] == p else None
        return rs[min(i, len(rs) - 1)] if rs else None

    def dflash(self, p, exact):
        return self._at(self.D, self.Da, p, exact) if self.D else None

    def head(self, p, exact, variants=None):
        """(depth recorded, kept, variant) of the head's round for position p: exact - the deepest round
        anchored at p among the variants; aligned - the nearest anchor at or after p (ties: deepest)."""
        best = None
        for v, (rs, an) in self.H.items():
            if variants is not None and v not in variants:
                continue
            x = self._at(rs, an, p, exact)
            if x is None:
                continue
            key = (-x.a if not exact else 0, x.bs)
            if best is None or key > best[0]:
                best = (key, x, v)
        return (best[1].bs - 1, best[1].hit, best[2]) if best else None


def options(arms, cc, p, cfg, exact):
    """[(arm, tokens, ms, tag)] at position p (tokens not yet capped)."""
    out = []
    use_d = cfg in ("arm", "full", "blockA", "blockB", "blockC", "allB", "allC")
    use_h = cfg in ("arm", "depth", "full", "allB", "allC")
    if use_d:
        x = arms.dflash(p, exact)
        if x is not None:
            if cfg in ("blockA", "blockB", "blockC", "allB", "allC"):
                curve = cfg[-1]
                for k in range(1, x.bs):
                    out.append((D_, min(x.hit, k) + 1, cc.dblock(k, curve), ("D", k)))
            else:
                out.append((D_, x.hit + 1, cc.D, ("D", x.bs - 1)))
    if use_h:
        h = arms.head(p, exact, ("mtp0+q",) if cfg == "arm" else None)
        if h is not None:
            d, hit, _ = h
            depths = [d] if cfg == "arm" else range(1, d + 1)
            for k in depths:
                out.append((H_, min(hit, k) + 1, cc.H[k], ("H", k)))
    return out


# ---------------------------------------------------------------- the dynamic program

def oracle(arms, cc, cfg, exact, N=None):
    """Minimum ms to emit N tokens -> (ms, stats). State: (last arm, DFlash drafted yet)."""
    N = arms.N if N is None else N
    if N <= 0:
        return INF, {}
    both = cfg in ("arm", "full", "allB", "allC")
    X = cc.X if both else 0.0
    late = max(0.0, arms.first.get("dflash", 0.0) - X)
    f = [[INF] * 6 for _ in range(N + 1)]
    ch = [[None] * 6 for _ in range(N + 1)]
    f[N] = [0.0] * 6
    opts = [None] * N
    for p in range(N - 1, -1, -1):
        left = N - p
        op = [(a, min(n, left), ms, tag) for a, n, ms, tag in options(arms, cc, p, cfg, exact)]
        opts[p] = op
        for last in (D_, H_, P_):
            for dst in (0, 1):
                s = last * 2 + dst
                best, arg = cc.b + f[p + 1][P_ * 2 + dst], ("P", 1, cc.b)
                for a, n, ms, tag in op:
                    if a == D_:
                        c = ms + (0.0 if dst else late)
                        v = c + f[p + n][D_ * 2 + 1]
                    else:
                        c = ms + (cc.catch if last == D_ else cc.a if last == P_ else 0.0)
                        v = c + f[p + n][H_ * 2 + dst]
                    if v < best:
                        best, arg = v, (tag, n, c)
                f[p][s] = best
                ch[p][s] = arg
    # the first round: a drafter's (its first-round extra + X), not a plain step
    best, start = INF, None
    for a, n, ms, tag in opts[0]:
        if a == D_:
            c = ms + arms.first.get("dflash", 0.0) + X
            v = c + f[n][D_ * 2 + 1]
            s = D_ * 2 + 1
        else:
            c = ms + arms.first.get("mtp0+q", max(arms.first.values(), default=0.0)) + X
            v = c + f[n][H_ * 2 + 0]
            s = H_ * 2 + 0
        if v < best:
            best, start = v, (tag, n, c, s)
    if start is None:
        return INF, {}
    stats = dict(D=0, H={}, P=0, switches=0, dtok=0, htok=0)
    tag, n, c, s = start
    p, prev = 0, tag[0]
    _count(stats, tag, n)
    p += n
    while p < N:
        tag, n, c = ch[p][s]
        kind = tag[0] if isinstance(tag, tuple) else "P"
        if kind != prev:
            stats["switches"] += 1
        _count(stats, tag, n)
        dst = s % 2
        if kind == "D":
            s = D_ * 2 + 1
        elif kind == "H":
            s = H_ * 2 + dst
        else:
            s = P_ * 2 + dst
        prev = kind
        p += n
    return best, stats


def _count(stats, tag, n):
    if tag == "P":
        stats["P"] += 1
    elif tag[0] == "D":
        stats["D"] += 1
        stats["dtok"] += n
    else:
        stats["H"][tag[1]] = stats["H"].get(tag[1], 0) + 1
        stats["htok"] += n


# ---------------------------------------------------------------- a causal predictor

def predict(arms, cc, hl=8.0, explore=32, prior=0.6, w0=2.0, amort=8.0, N=None, depth=True, priors=None,
            commit=0):
    """The causal cost-table policy of the module docstring -> (ms, stats). `explore`: tokens after which a
    drafter not run gets one probe round; `depth` False: the head's depth fixed at its most common recorded
    one (the arm choice only); `priors` {"D": [alpha_k], "H": [alpha_k]}: per-position priors (a class state)
    in place of `prior`; `commit` > 0: learn (a plain mean) and probe each drafter every 8 tokens over the
    first `commit` tokens only, then keep the choice those estimates give (detect, then commit)."""
    N = arms.N if N is None else N
    if commit:
        hl, explore = 1e12, 8
    lam = 0.5 ** (1.0 / hl)
    est = {"D": ([0.0] * 8, [0.0] * 8), "H": ([0.0] * 8, [0.0] * 8)}

    def tau(arm, d):
        num, den = est[arm]
        t, pr = 1.0, 1.0
        for k in range(d):
            pk = priors[arm][min(k, len(priors[arm]) - 1)] if priors and priors.get(arm) else prior
            pr *= (num[k] + pk * w0) / (den[k] + w0)
            t += pr
        return t

    def learn(arm, d, hit):
        num, den = est[arm]
        for k in range(len(num)):
            num[k] *= lam
            den[k] *= lam
        for k in range(d):
            if hit >= k:                    # draft k + 1 reached
                den[k] += 1.0
                num[k] += 1.0 if hit > k else 0.0

    both = bool(arms.D) and bool(arms.H)
    X = cc.X if both else 0.0
    late = max(0.0, arms.first.get("dflash", 0.0) - X)
    p, t, last, dst, first = 0, 0.0, None, False, True
    idle = {"D": 0, "H": 0}                 # tokens since each drafter last ran
    stats = dict(D=0, H={}, P=0, switches=0, probes=0)
    hmax = max((max(x.bs for x in rs) - 1 for rs, _ in arms.H.values()), default=0)
    if not depth and arms.H:
        ds = [x.bs - 1 for rs, _ in arms.H.values() for x in rs]
        hdepths = [max(set(ds), key=ds.count)]
    else:
        hdepths = list(range(1, hmax + 1))
    while p < N:
        left = N - p
        x = arms.dflash(p, False)
        cand = []
        if x is not None:
            pen = (0.0 if (dst or first) else late) / amort
            cand.append((tau("D", x.bs - 1) / (cc.D + pen), "D", x.bs - 1))
        if arms.H:
            pen = (cc.catch if last == "D" else cc.a if last == "P" else 0.0) / amort
            for d in hdepths:
                cand.append((tau("H", d) / (cc.H[d] + pen), "H", d))
        if not first:
            cand.append((1.0 / cc.b, "P", 0))
        cand.sort(reverse=True)
        _, arm, d = cand[0]
        if not first and not (commit and p >= commit):
            for other in ("D", "H"):
                if other != arm and idle[other] >= explore and any(c[1] == other for c in cand):
                    arm, d = next((c[1], c[2]) for c in cand if c[1] == other)
                    stats["probes"] += 1
                    break
        if arm == "D":
            n, ms = min(x.hit + 1, left), cc.D + (0.0 if (dst or first) else late)
            if not (commit and p >= commit):
                learn("D", x.bs - 1, x.hit)
            dst = True
            stats["D"] += 1
        elif arm == "H":
            # the nearest recorded round deep enough (else the deepest of the nearest): kept drafts at depth d
            ys = [y for y in (arms._at(rs, an, p, False) for rs, an in arms.H.values()) if y is not None]
            deep = [y for y in ys if y.bs - 1 >= d]
            hh = min(deep, key=lambda y: y.a) if deep else max(ys, key=lambda y: (y.bs, -y.a))
            d = min(d, hh.bs - 1)
            kept = min(hh.hit, d)
            n = min(kept + 1, left)
            ms = cc.H[d] + (cc.catch if last == "D" else cc.a if last == "P" else 0.0)
            if not (commit and p >= commit):
                learn("H", d, kept)
            stats["H"][d] = stats["H"].get(d, 0) + 1
        else:
            n, ms = 1, cc.b
            stats["P"] += 1
        if first:
            ms += X + arms.first.get("dflash" if arm == "D" else "mtp0+q", 0.0)
            first = False
        if last is not None and arm != last:
            stats["switches"] += 1
        for k in idle:
            idle[k] = 0 if k == arm else idle[k] + n
        last = arm
        p += n
        t += ms
    return t, stats


# ---------------------------------------------------------------- per cell

def cell_rows(run, key, hl, explore, windows=()):
    cc = run.cell(key)
    rounds = run.rounds(key)
    out = dict(run=run.label, model=run.model, cell=key, own=run.own, max=run.data["args"].get("max_tokens"))
    tps = {}
    for v in run.fixed:
        xs = [replay_fixed(cc, run.R[(r, key, v)]) for r in rounds if (r, key, v) in run.R]
        if xs:
            tps[v] = st.median(xs)
    if not tps or "dflash" not in tps:
        return None
    best_v = max(tps, key=tps.get)
    best = tps[best_v]
    out.update(best=best_v, best_tps=1000 * best, plain_tps=cc.plain_tps)
    for v, x in tps.items():
        out[f"fixed:{v}"] = x / best
    raw = {}
    for v in run.fixed + ["auto"]:
        xs = [raw_tpms(run.R[(r, key, v)]) for r in rounds if (r, key, v) in run.R]
        if xs:
            raw[v] = st.median(xs)
    out["auto_measured"] = raw["auto"] / max(raw[v] for v in run.fixed if v in raw) if "auto" in raw else None
    out["ceiling"] = max(tps.get("dflash", 0), tps.get("mtp0+q", 0)) / best
    stats = {}
    for cfg in CONFIGS:
        for exact in (False, True):
            name = f"{cfg}{'_exact' if exact else ''}"
            xs = []
            for r in rounds:
                arms = Arms(run, key, r)
                if not arms.D:
                    continue
                ms, s = oracle(arms, cc, cfg, exact)
                xs.append(arms.N / ms)
                stats.setdefault(name, s)
            out[name] = st.median(xs) / best if xs else None
    xs = []
    for r in rounds:
        arms = Arms(run, key, r)
        ms, s = predict(arms, cc, hl=hl, explore=explore)
        xs.append(arms.N / ms)
        stats.setdefault("pred", s)
    out["pred"] = st.median(xs) / best
    pri = {"D": [a for a, _ in alphas([run.R[(r, key, "dflash")] for r in rounds if (r, key, "dflash") in run.R], 8)],
           "H": [a for a, _ in alphas([run.R[(r, key, v)] for r in rounds for v in run.heads if (r, key, v) in run.R])]}
    xs = []
    for r in rounds:
        arms = Arms(run, key, r)
        ms, s = predict(arms, cc, hl=hl, explore=explore, priors=pri, w0=8.0)
        xs.append(arms.N / ms)
        stats.setdefault("pred_prior", s)
    out["pred_prior"] = st.median(xs) / best
    xs = []
    for r in rounds:                        # the class's keep rates frozen: one choice per class, no learning
        arms = Arms(run, key, r)
        ms, s = predict(arms, cc, priors=pri, w0=1e12, explore=10 ** 9)
        xs.append(arms.N / ms)
        stats.setdefault("pred_class", s)
    out["pred_class"] = st.median(xs) / best
    xs = []
    for r in rounds:                        # detect over the first 64 tokens, then commit
        arms = Arms(run, key, r)
        ms, s = predict(arms, cc, commit=64, w0=1.0)
        xs.append(arms.N / ms)
        stats.setdefault("pred_commit", s)
    out["pred_commit"] = st.median(xs) / best
    xs = []
    for r in rounds:
        arms = Arms(run, key, r)
        ms, s = predict(arms, cc, hl=hl, explore=explore, depth=False)
        xs.append(arms.N / ms)
        stats.setdefault("pred_arm", s)
    out["pred_arm"] = st.median(xs) / best
    for W in windows:
        xs = []
        for r in rounds:
            ms, N = window(run, key, r, cc, W)
            xs.append(N / ms)
        out[f"win{W}"] = st.median(xs) / best
    out["stats"] = stats
    return out


def fmt_stats(s):
    if not s:
        return "-"
    h = "/".join(f"{k}:{v}" for k, v in sorted(s["H"].items()))
    return f"D{s['D']} H[{h}] P{s['P']} sw{s['switches']}"


# ---------------------------------------------------------------- the formula check

def alphas(rss, full=None):
    """Per draft position: (alpha_k, reached n_k) over drafted rounds (a DFlash block cut at the end out)."""
    reach, kept = {}, {}
    for rs in rss:
        for x in rs:
            if x.kind not in "DH" or (full and x.bs != full):
                continue
            d = x.bs - 1
            for k in range(d):
                if x.hit >= k:
                    reach[k] = reach.get(k, 0) + 1
                    kept[k] = kept.get(k, 0) + (x.hit > k)
    return [(kept[k] / reach[k], reach[k]) for k in sorted(reach)]


def tau_of(al, d):
    t, pr = 1.0, 1.0
    for a, _ in al[:d]:
        pr *= a
        t += pr
    return t


def formula_rows(run, key, draft_ms):
    """One row per fixed variant (and auto) of a cell; draft_ms = the head's cost per draft (ms, a probe)."""
    cc = run.cell(key)
    rounds = run.rounds(key)
    rows = []
    for v in run.fixed + ["auto"]:
        rss = [run.R[(r, key, v)] for r in rounds if (r, key, v) in run.R]
        if not rss:
            continue
        reqs = [run.reqs[(r, key, v)] for r in rounds if (r, key, v) in run.R]
        drafted = [x for rs in rss for x in rs[1:] if x.kind in "DH"]
        row = dict(run=run.label, model=run.model, cell=key, variant=v, P=cc.P_mean,
                   max=run.data["args"].get("max_tokens"))
        tot_ms = sum(x.ms for rs in rss for x in rs)
        tot_n = sum(x.n for rs in rss for x in rs)
        wall = sum((o["n"] - 1) / o["tps"] for o in reqs) * 1000.0
        row["meas"] = sum(o["n"] - 1 for o in reqs) / wall * cc.P_mean     # pooled, x plain pooled
        row["first_share"] = sum(first_extra(rs) for rs in rss) / wall
        bursts = [x for rs in rss for x in rs if x.kind == "B"]
        row["burst_tok"] = sum(x.n for x in bursts) / tot_n
        row["burst_ms"] = sum(x.ms for x in bursts) / wall
        row["outside"] = 1.0 - tot_ms / wall
        row["lookup_tok"] = sum(x.n for rs in rss for x in rs if x.kind == "L") / tot_n
        if v == "auto":
            shs = [x for rs in rss for x in rs if x.nsh]
            row["shadow_share"] = sum(x.nsh * (run.sh0 + run.shb * x.fed) for x in shs) / wall
            row["shadows"] = sum(x.nsh for x in shs)
            row["D_share"] = sum(x.n for rs in rss for x in rs if x.kind == "D") / tot_n
            rows.append(row)
            continue
        if v == "dflash":
            al = alphas(rss, full=8)
            d = 7
            steady = [x.ms for x in drafted if x.bs == 8]
            draft = cc.Dd
        else:
            al = alphas(rss)
            ds = [x.bs - 1 for x in drafted]
            d = max(set(ds), key=ds.count) if ds else 0
            steady = [x.ms for x in drafted if x.bs == d + 1]
            draft = draft_ms * d
        if not steady:
            continue
        mix = v == "mtp0+q"
        if mix:                                  # the depth mix as run: per round its own tau and cost
            taus = [tau_of(al, x.bs - 1) for x in drafted]
            cost = [x.ms for x in drafted]
            row["tau"] = st.mean(taus)
            row["c"] = st.mean(cost) / cc.P_mean
            row["depth"] = "mix " + "/".join(f"{k}:{ds.count(k)}" for k in sorted(set(ds)))
        else:
            row["tau"] = tau_of(al, d)
            row["c"] = st.mean(steady) / cc.P_mean
            row["depth"] = str(d)
        row["alpha"] = [round(a, 3) for a, _ in al[:7]]
        row["tok_round"] = float(st.mean([x.n for x in drafted]))
        row["S_formula"] = row["tau"] / row["c"]
        row["verify"] = (st.mean(steady) - draft) / cc.P_mean if not mix else None
        row["c_textbook"] = 1.0 + draft / cc.P_mean if not mix else None
        row["S_textbook"] = row["tau"] / row["c_textbook"] if not mix else None
        # the request as the trace has it: every round's own time, first included / out
        row["S_trace"] = (tot_n / tot_ms) * cc.P_mean
        row["S_steady"] = (tot_n / (tot_ms - sum(first_extra(rs) for rs in rss))) * cc.P_mean
        rows.append(row)
    return rows


def divergence(run, key):
    """The first position where each variant's text leaves DFlash's (greedy near-ties; per cell, round 0)."""
    r = run.rounds(key)[0]
    if (r, key, "dflash") not in run.reqs:
        return {}
    base = tokens_of(run.reqs[(r, key, "dflash")]["trace"])
    out = {}
    for v in run.fixed + ["auto"]:
        o = run.reqs.get((r, key, v))
        if not o or not o.get("trace") or v == "dflash":
            continue
        t = tokens_of(o["trace"])
        n = min(len(t), len(base))
        out[v] = next((i for i in range(n) if t[i] != base[i]), n if len(t) == len(base) else n)
    return out


# ---------------------------------------------------------------- the window oracle

def window(run, key, rnd, cc, W):
    """Hindsight per window of W tokens: for each window the fixed variant (DFlash or a head variant, its
    rounds as recorded, aligned at the window's start) that covers it in the least ms per token; switch and
    first costs as the DP's. A bound for a policy that knows the regime, not the next round -> (ms, N)."""
    arms = Arms(run, key, rnd)
    vs = [v for v in ["dflash"] + run.heads if (rnd, key, v) in run.R]
    seqs = {v: (run.R[(rnd, key, v)], [x.a for x in run.R[(rnd, key, v)]]) for v in vs}
    N = arms.N
    X = cc.X if len(vs) > 1 else 0.0
    late = max(0.0, arms.first.get("dflash", 0.0) - X)
    p, t, last, dst = 0, 0.0, None, False
    while p < N:
        best = None
        for v in vs:
            rs, an = seqs[v]
            i = min(bisect.bisect_left(an, p), len(rs) - 1)
            q, ms = p, 0.0
            prev = last
            for j, x in enumerate(rs[i:]):
                if x.kind not in "DHB":
                    continue
                n = min(x.n, N - q)
                c = cc.steady(x)
                if p == 0 and q == 0:
                    c += X + arms.first.get(v, 0.0)
                elif x.kind == "D" and not dst and prev != "D":
                    c += late
                if x.kind == "H" and prev == "D":
                    c += cc.catch
                prev = x.kind if x.kind != "B" else "P"
                ms += c
                q += n
                if q >= min(p + W, N):
                    break
            if q > p and (best is None or ms / (q - p) < best[0]):
                best = (ms / (q - p), v, q, ms, prev)
        _, v, q, ms, prev = best
        if v == "dflash":
            dst = True
        t, p, last = t + ms, q, prev
    return t, N


# ---------------------------------------------------------------- the head's confidence (acceptance probe)

def probe_rows(path, run, head="q8", thetas=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
    """accept_probe.py's JSON: the head's chain of KMAX drafts and its confidence at every generated position
    of the target's own trajectory. Per text, with the 9B run's cost table (the same cell, else the same
    mode): the fixed depths, the exact per-position depth oracle (DP over positions, plain steps allowed,
    the head's catch-up after plain steps), and a confidence rule: draft while the product of the drafts'
    confidences stays >= theta; the first draft below it is made (its cost wasted) and not verified; none
    kept -> a plain step. -> rows, calibration."""
    d = json.load(open(path))
    kmax = int(d["args"]["kmax"])
    cms = d["costs"]["ms"]
    skip = d["costs"].get("skip", 0)
    c_h = st.median(cms[f"{head} draft k=1"][skip:])
    rows, calib = [], {}
    for t in d["texts"]:
        mode = t["mode"]
        sampled = mode != "greedy"
        key = t["key"] + ("@s" if sampled else "")
        if key not in run.keys:
            key = next(k for k in run.keys if k.endswith("@s") == sampled)
        cc = run.cell(key)
        gen, h = t["gen"], t["heads"][head]
        chain, conf = h["chain"], h["conf"]
        n = len(chain)

        def acc(i, k):
            a = 0
            while a < k and i + 1 + a < len(gen) and chain[i][a] == gen[i + 1 + a]:
                a += 1
            return a
        for i in range(n):
            pr = 1.0
            for j in range(kmax):
                if j and acc(i, j) < j:
                    break
                pr *= conf[i][j]
                b = min(9, int(conf[i][j] * 10))
                c = calib.setdefault((mode, j, b), [0, 0])
                c[0] += 1
                c[1] += acc(i, j + 1) == j + 1
        H = {k: cc.H[k] for k in range(1, kmax + 1)}

        def walk(policy):
            i, ms, last = 0, 0.0, None
            while i < n:
                k, made = policy(i)
                if k == 0:
                    ms += cc.b + c_h * made
                    i, last = i + 1, "P"
                else:
                    a = acc(i, k)
                    ms += H[k] + c_h * (made - k) + (cc.a if last == "P" else 0.0)
                    i, last = i + a + 1, "H"
            return n / ms
        res = {f"k{k}": walk(lambda i, k=k: (k, k)) for k in range(1, kmax + 1)}

        def rule(theta):
            def pol(i):
                pr, k = 1.0, 0
                for j in range(kmax):
                    pr *= conf[i][j]
                    if pr < theta:
                        return k, j + 1
                    k = j + 1
                return k, k
            return pol
        for th in thetas:
            res[f"conf{th}"] = walk(rule(th))

        # the cost-table rule: after each draft, the value of verifying d <= j drafts is E[tokens](d) -
        # lam * ms(d), E from the drafts' confidences (calibrated, see the table), lam = the request's own
        # tokens per ms so far; one more draft is made while its estimate (its confidence taken as the last
        # one's) beats the best so far
        state = {"tok": 0.0, "ms": 0.0}

        def value(i, j, d, lam, extra=None):
            pr, e = 1.0, 1.0
            for m in range(d):
                pr *= conf[i][m] if m < j else extra
                e += pr
            cost = (H[d] + c_h * max(0, j - d)) if d else (cc.b + c_h * j)
            return e - lam * cost

        def gain(i):
            lam = (state["tok"] + 20.0) / (state["ms"] + 20.0 * cc.b / 1.2)
            j = 1
            while True:
                best = max(range(j + 1), key=lambda d: value(i, j, d, lam))
                if j < kmax and value(i, j, j + 1, lam, conf[i][j - 1]) > value(i, j, best, lam):
                    j += 1
                    continue
                return best, j

        def walk2(policy):
            i, ms, last = 0, 0.0, None
            state["tok"], state["ms"] = 0.0, 0.0
            while i < n:
                k, made = policy(i)
                if k == 0:
                    dt, i2, last = cc.b + c_h * made, i + 1, "P"
                else:
                    a = acc(i, k)
                    dt = H[k] + c_h * (made - k) + (cc.a if last == "P" else 0.0)
                    i2, last = i + a + 1, "H"
                state["tok"] += i2 - i
                state["ms"] += dt
                ms, i = ms + dt, i2
            return n / ms
        res["costrule"] = walk2(gain)
        # the exact oracle: f[i][last] (last: 0 head / 1 plain)
        f = [[0.0, 0.0] for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            for last in (0, 1):
                best = cc.b + f[i + 1][1]
                for k in range(1, kmax + 1):
                    a = acc(i, k)
                    best = min(best, H[k] + (cc.a if last else 0.0) + f[min(n, i + a + 1)][0])
                f[i][last] = best
        res["oracle"] = n / f[0][0]
        fixed = max(res[f"k{k}"] for k in range(1, kmax + 1))
        rows.append(dict(text=t["key"], cls=t["cls"], mode=mode, cost_cell=key, plain=1.0 / cc.b,
                         **{k: v / fixed for k, v in res.items()},
                         best_k=max(range(1, kmax + 1), key=lambda k: res[f"k{k}"])))
    return rows, calib, c_h


# ---------------------------------------------------------------- several rows (paper estimate)

# 9B decode step (ms) by rows, from the docs: models.md (library bump, B = 1 / 8 / 16) and kernels.md
# (mrqmm whole step at B = 4 / 8 / 16, ctx 1K); B = 2 from knobs.md's 2-row verify block (x1.17 of a step).
STEP_CURVES = {
    "models.md": {1: 26.6, 2: 26.6 * 1.17, 8: 41.7, 16: 61.4},
    "kernels.md": {1: 26.6, 2: 26.6 * 1.17, 4: 31.0, 8: 34.0, 16: 52.0},
}


def step_at(curve, rows):
    pts = sorted(curve.items())
    for (r0, t0), (r1, t1) in zip(pts, pts[1:]):
        if r0 <= rows <= r1:
            return t0 + (t1 - t0) * (rows - r0) / (r1 - r0)
    (r0, t0), (r1, t1) = pts[-2], pts[-1]
    return t1 + (t1 - t0) / (r1 - r0) * (rows - r1)       # (beyond 16 rows: extrapolated)


def rows_estimate(alpha_by_cls, h_by_depth, curves=STEP_CURVES, Bs=(1, 2, 3, 4), gammas=(1, 2, 3)):
    """Speed-up of a head round at depth g for each of B rows (one verify of B (g + 1) rows) over B plain
    rows, = tau(g) T(B) / (T(B (g + 1)) + g o(B)); o = the head's own work per draft, calibrated so that B = 1
    reproduces the measured lone-row round h_by_depth[g] (o = (h[g] - T(g + 1)) / g); o(B) = o (shared, the
    head's weights read once) or B o (per row). An estimate from step costs, not a measurement."""
    out = []
    for cls, al in alpha_by_cls.items():
        for cname, cur in curves.items():
            for g in gammas:
                tau = 1.0
                pr = 1.0
                for a in al[:g]:
                    pr *= a
                    tau += pr
                o = max(0.0, (h_by_depth[g] - step_at(cur, g + 1)) / g)
                for B in Bs:
                    plain = step_at(cur, B)
                    for share in ("shared", "per row"):
                        oo = o if share == "shared" else B * o
                        sp = tau * plain / (step_at(cur, B * (g + 1)) + g * oo)
                        out.append(dict(cls=cls, curve=cname, g=g, B=B, head=share, tau=tau, o=o, speedup=sp))
    return out


def autocorr(run, key):
    """Per fixed variant: the lag-1 autocorrelation of kept drafts between consecutive rounds, P(kept 0) and
    P(kept 0 | the previous round kept 0) (each request's drafted rounds, pooled)."""
    out = {}
    for v in run.fixed:
        pairs, zs = [], []
        for r in run.rounds(key):
            h = [x.hit for x in run.R.get((r, key, v), []) if x.kind in "DH"]
            pairs += list(zip(h, h[1:]))
            zs += [x == 0 for x in h]
        if len(pairs) < 20:
            continue
        xs = [a for a, _ in pairs] + [pairs[-1][1]]
        m = st.mean(xs)
        var = sum((a - m) ** 2 for a in xs)
        r1 = sum((a - m) * (b - m) for a, b in pairs) / var if var else 0.0
        z0 = sum(a == 0 for a, _ in pairs)
        out[v] = (r1, st.mean(zs), sum(a == 0 and b == 0 for a, b in pairs) / z0 if z0 else float("nan"))
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="*", help="ab_mtp.py --trace runs")
    ap.add_argument("--cells", default="")
    ap.add_argument("--hl", type=float, default=8.0, help="the predictor's half-life, rounds of an arm")
    ap.add_argument("--explore", type=int, default=32, help="the predictor's probe of an idle drafter, tokens")
    ap.add_argument("--windows", default="16,64", help="window oracles, tokens (empty: none)")
    ap.add_argument("--formula", action="store_true", help="the formula check table")
    ap.add_argument("--divergence", action="store_true")
    ap.add_argument("--draft-ms", default="9b=5.1,27b=7.0",
                    help="the head's cost per draft (ms) by model for the textbook formula (a probe's synced "
                         "stage: docs/perf/2026-11-16/mtp_head.md, raw/mtp_head9b)")
    ap.add_argument("--probe", default="", help="accept_probe.py's JSON (the head's confidence); its costs "
                    "from the first run given")
    ap.add_argument("--rows", action="store_true", help="the several-rows estimate (alpha from the runs given)")
    ap.add_argument("--out", default="", help="a directory for the CSVs")
    a = ap.parse_args()
    dms = dict(x.split("=") for x in a.draft_ms.split(","))
    cells = set(a.cells.split(",")) if a.cells else None
    windows = [int(x) for x in a.windows.split(",") if x]
    allrows, frows = [], []
    runs = [Run(p) for p in a.json]
    if len(runs) > 1:                       # labels relative to the inputs' common directory
        root = os.path.commonpath([os.path.abspath(p) for p in a.json])
        for run in runs:
            run.label = os.path.relpath(os.path.abspath(run.path), root)
    for run in runs:
        run.c_h = float(dms["27b" if "27b" in run.model.lower() else "9b"])
    for run in runs:
        print(f"\n### {run.label} ({run.model}; {'own' if run.own else 'shared'} state; fixed {', '.join(run.fixed)})")
        print(f"costs: X {run.X:.0f} ms, DFlash drafter block (shadow) {run.sh0:.1f} ms, the head's catch-up "
              f"after DFlash {run.catch:.1f} ms")
        hdr = ["cell", "best", "tok/s", "auto", "ceil", "arm", "arm=", "depth", "dep=", "full", "full=",
               "blkA", "blkB", "blkC", "allC", "allC="] + [f"win{w}" for w in windows] + ["pred", "predP", "predA", "predC", "pred64"]
        print(" ".join(f"{h:>7s}" if i else f"{h:12s}" for i, h in enumerate(hdr)))
        for key in run.keys:
            if cells and key not in cells:
                continue
            row = cell_rows(run, key, a.hl, a.explore, windows)
            if row is None:
                continue
            cc0 = run.cell(key)
            allrows.append(row)
            vals = [row["best"], f"{row['best_tps']:.1f}", row["auto_measured"], row["ceiling"], row["arm"],
                    row["arm_exact"], row["depth"], row["depth_exact"], row["full"], row["full_exact"],
                    row["blockA"], row["blockB"], row["blockC"], row["allC"], row["allC_exact"]] + \
                [row[f"win{w}"] for w in windows] + [row["pred"], row["pred_prior"], row["pred_arm"], row["pred_class"],
                                                   row["pred_commit"]]
            print(f"{key:12s} " + " ".join(f"{x:7.3f}" if isinstance(x, float) else f"{str(x):>7s}" for x in vals))
            print(f"{'':12s}   costs: P {cc0.P:.1f} b {cc0.b:.1f} a {cc0.a:.1f} ({cc0.burst_src}) D {cc0.D:.1f} "
                  + " ".join(f"H{d} {cc0.H[d]:.1f}" for d in range(1, 5))
                  + f" | full: {fmt_stats(row['stats'].get('full'))} | pred: {fmt_stats(row['stats'].get('pred'))}")
            if a.divergence:
                print(f"{'':12s}   texts part from dflash's at: {divergence(run, key)}; X / request: "
                      f"{100 * run.X / (row['plain_tps'] and (Arms(run, key, run.rounds(key)[0]).N / row['best_tps'] * 1000)):.2f} %")
                print(f"{'':12s}   kept drafts, lag-1 autocorrelation / P(0) / P(0 | 0): " + ", ".join(
                    f"{v} {x[0]:.2f} / {x[1]:.2f} / {x[2]:.2f}" for v, x in autocorr(run, key).items()))
            if a.formula or a.rows:
                m = "27b" if "27b" in run.model else "9b"
                frows += formula_rows(run, key, float(dms[m]))
    if a.formula:
        print("\n## formula check: S = tau / c (c = mean steady round / plain step) against the measured speed-up")
        print(f"{'run':38s} {'cell':12s} {'variant':8s} {'depth':>14s} {'tau':>5s} {'tok/r':>5s} {'c':>5s} "
              f"{'V/P':>5s} {'S_tb':>5s} {'S_f':>5s} {'S_st':>5s} {'S_tr':>5s} {'meas':>5s} {'first':>6s} "
              f"{'burst':>6s} {'outs':>6s}")
        for r in frows:
            if r["variant"] == "auto":
                print(f"{r['run']:38s} {r['cell']:12s} {'auto':8s} shadows {r['shadows']} = "
                      f"{100 * r['shadow_share']:.1f} % of the time, first {100 * r['first_share']:.1f} %, "
                      f"bursts {100 * r['burst_ms']:.1f} %, outside rounds {100 * r['outside']:.1f} %, "
                      f"DFlash {100 * r['D_share']:.0f} % of tokens, lookup {100 * r['lookup_tok']:.1f} %, "
                      f"meas {r['meas']:.3f}")
                continue
            f = lambda x: f"{x:5.2f}" if isinstance(x, float) else f"{'-':>5s}"  # noqa: E731
            print(f"{r['run']:38s} {r['cell']:12s} {r['variant']:8s} {r['depth']:>14s} {f(r['tau'])} "
                  f"{f(r['tok_round'])} {f(r['c'])} {f(r['verify'])} {f(r['S_textbook'])} {f(r['S_formula'])} "
                  f"{f(r['S_steady'])} {f(r['S_trace'])} {f(r['meas'])} {100 * r['first_share']:5.1f}% "
                  f"{100 * r['burst_ms']:5.1f}% {100 * r['outside']:5.1f}%")
    if allrows:
        print("\n## all cells: oracle / best fixed variant (replayed); auto as measured")
        names = ["auto_measured", "ceiling"] + [f"{c}{e}" for c in CONFIGS for e in ("", "_exact")] + \
            [f"win{w}" for w in windows] + ["pred", "pred_prior", "pred_arm", "pred_class", "pred_commit"]
        for name in names:
            xs = [r[name] for r in allrows if r.get(name) is not None]
            print(f"{name:14s} median {st.median(xs):.3f}  min {min(xs):.3f}  max {max(xs):.3f}  "
                  f">= 0.97: {sum(x >= 0.97 for x in xs)} of {len(xs)}  > 1.03: {sum(x > 1.03 for x in xs)}")
    if allrows and len(runs) > 1:
        print("\n## per model and cell: medians over the runs (each run's cell / its best fixed variant)")
        names = ["auto_measured", "ceiling", "arm", "arm_exact", "depth", "full", "full_exact", "blockA", "blockB",
                 "blockC", "allC"] + [f"win{w}" for w in windows] + ["pred", "pred_prior", "pred_arm", "pred_class", "pred_commit"]
        print(f"{'model':5s} {'cell':16s} {'runs':>4s} {'best':>14s} " + " ".join(f"{n[:9]:>9s}" for n in names))
        groups = {}
        for r in allrows:
            groups.setdefault(("27B" if "27b" in r["model"] else "9B", f"{r['cell']}/{r['max']}"), []).append(r)
        for (m, cell), rs in groups.items():
            bests = "/".join(sorted({r["best"] for r in rs}))
            print(f"{m:5s} {cell:16s} {len(rs):4d} {bests:>14s} "
                  + " ".join(f"{st.median([r[n] for r in rs if r.get(n) is not None]):9.3f}" for n in names))
    if frows and len(runs) > 1 and a.formula:
        print("\n## formula check, medians over the runs")
        cols = ["tau", "tok_round", "c", "verify", "S_textbook", "S_formula", "S_steady", "S_trace", "meas",
                "first_share", "burst_ms", "outside", "shadow_share"]
        print(f"{'model':5s} {'cell':16s} {'variant':8s} {'n':>2s} " + " ".join(f"{c[:8]:>8s}" for c in cols))
        groups = {}
        for r in frows:
            groups.setdefault(("27B" if "27b" in r["model"] else "9B", f"{r['cell']}/{r['max']}", r["variant"]),
                              []).append(r)
        for (m, cell, v), rs in sorted(groups.items()):
            vals = []
            for c in cols:
                xs = [r[c] for r in rs if isinstance(r.get(c), float)]
                vals.append(f"{st.median(xs):8.3f}" if xs else f"{'-':>8s}")
            print(f"{m:5s} {cell:16s} {v:8s} {len(rs):2d} " + " ".join(vals))
    prows = []
    if a.probe and runs:
        prows, calib, c_h = probe_rows(a.probe, runs[0])
        print(f"\n## the head's confidence ({os.path.basename(a.probe)}; costs of {runs[0].label}; a wasted "
              f"draft {c_h:.2f} ms): tok/ms / the best fixed depth of the text")
        ks = [k for k in prows[0] if k.startswith("k") or k.startswith("conf") or k in ("costrule", "oracle")]
        print(f"{'text':10s} {'mode':8s} {'best':>4s} " + " ".join(f"{k:>8s}" for k in ks))
        for r in prows:
            print(f"{r['text']:10s} {r['mode']:8s} {'k' + str(r['best_k']):>4s} " + " ".join(f"{r[k]:8.3f}" for k in ks))
        print("calibration (mode, draft, conf bin: kept / reached):")
        for mode in ("greedy", "sampled"):
            for j in range(4):
                cells_ = [(b, calib.get((mode, j, b))) for b in range(10)]
                print(f"  {mode:8s} draft {j + 1}: " + " ".join(
                    f"{b / 10:.1f}:{c[1] / c[0]:.2f}({c[0]})" for b, c in cells_ if c and c[0] >= 5))
    rrows = []
    if a.rows:
        al = {}
        for r in frows:                     # 9B, 2K cells: mtp3+q's alpha_1..3
            if "27b" in r["model"] or not r["cell"].endswith(("2k-0", "2k-0@s")):
                continue
            if r["variant"] == "mtp3+q" and r.get("alpha"):
                al.setdefault(r["cell"], []).append(r["alpha"])
        alpha = {cell: [st.median(x[k] for x in xs) for k in range(3)] for cell, xs in al.items()}
        ccs = [run.cell(k) for run in runs if "27b" not in run.model and run.data["args"].get("max_tokens") == 1024
               for k in run.keys]           # (the 1024-token 9B runs: every depth 1..4 recorded)
        hdep = {g: st.median(c.H[g] / c.P for c in ccs) for g in (1, 2, 3)}     # in plain steps of the cell
        P9 = 1.0
        print("\n## several rows: a head round at depth g per row vs B plain rows (ESTIMATE from step costs)")
        print("in plain steps of a lone row (the curves scaled to 1 at one row); the lone row's head rounds used "
              "for the calibration: " + ", ".join(f"g{g} {v:.3f}" for g, v in sorted(hdep.items())))
        curves = {n: {r: t * P9 / c[1] for r, t in c.items()} for n, c in STEP_CURVES.items()}
        rrows = rows_estimate(alpha, hdep, curves)
        for cname in curves:
            for share in ("shared", "per row"):
                print(f"curve {cname}, the head's own work {share}:")
                print(f"  {'class':12s} {'g':>2s} " + " ".join(f"B={B:<5d}" for B in (1, 2, 3, 4)))
                for cls in alpha:
                    for g in (1, 2, 3):
                        xs = [x for x in rrows if x["cls"] == cls and x["curve"] == cname and x["head"] == share
                              and x["g"] == g]
                        print(f"  {cls:12s} {g:2d} " + " ".join(f"{x['speedup']:7.3f}" for x in xs))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        cols = ["run", "model", "cell", "max", "own", "best", "best_tps", "plain_tps", "auto_measured", "ceiling"] + \
            [f"{c}{e}" for c in CONFIGS for e in ("", "_exact")] + [f"win{w}" for w in windows] + \
            ["pred", "pred_prior", "pred_arm", "pred_class", "pred_commit"]
        _csv(os.path.join(a.out, "oracle_cells.csv"), cols + ["full_path", "pred_path", "pred_class_path"],
             [[r.get(c) for c in cols] + [fmt_stats(r["stats"].get("full")), fmt_stats(r["stats"].get("pred")),
                                         fmt_stats(r["stats"].get("pred_class"))]
              for r in allrows])
        if frows:
            fcols = ["run", "model", "cell", "max", "variant", "depth", "P", "tau", "tok_round", "c", "verify", "c_textbook",
                     "S_textbook", "S_formula", "S_steady", "S_trace", "meas", "first_share", "burst_tok",
                     "burst_ms", "outside", "lookup_tok", "alpha", "shadows", "shadow_share", "D_share"]
            _csv(os.path.join(a.out, "formula.csv"), fcols, [[r.get(c) for c in fcols] for r in frows])
        if prows:
            pc = list(prows[0].keys())
            _csv(os.path.join(a.out, "probe_conf.csv"), pc, [[r[c] for c in pc] for r in prows])
        if rrows:
            rc = list(rrows[0].keys())
            _csv(os.path.join(a.out, "rows_estimate.csv"), rc, [[r[c] for c in rc] for r in rrows])


def _csv(path, cols, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([round(x, 4) if isinstance(x, float) else x for x in r])


if __name__ == "__main__":
    main()
