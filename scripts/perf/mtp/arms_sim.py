#!/usr/bin/env python3
"""Replay the arm choice of QWEN_DRAFT=auto (mtp.Chooser) on recorded rounds: several versions of the rule
side by side, offline, no GPU (sibling of depth_sim.py, which replays the head's depth).

Input: ab_mtp.py --trace runs (one or more JSON files) that have, per (round, cell), a `dflash` request and
a request of the head alone as auto runs it (`mtp0+q`, the gated head; --head for another variant), and
the fixed variants the gate compares auto with (every variant with a trace but auto). From them:
  - each arm's rounds along the text: (position of the round's anchor, tokens out, ms, block, kept);
  - each arm's first round of a request less its steady round (`first`: the deferred prefill work of the
    drafter(s) that variant loaded, DFlash's window, the head's catch-up of its window);
  - from the run's auto requests [medians over the run]: what auto's first round costs beyond DFlash
    alone's (`X`: the other drafter's deferred share; the same X is charged when a rule starts on the
    head), a shadow draft (a head round with one less a steady one of the same block, + a part per
    position fed since DFlash's last draft, fitted), the head's first round after DFlash rounds less a
    steady one (its catch-up).

The replay drives each rule's real Chooser (that version's mtp.py, imported as is) through the calls _spec
makes: pick(now) / shadows() / done() / sample() / timed() and, where the version has them, charge(),
window() and close(); the class state (Clock) is kept across the run's auto requests in the order the run
made them, after a warm-up request on the run's first cell of each mode as ab_mtp.py's; a run made with
the shared state (ab_mtp.py's default) also feeds it the alone variants' steady rounds of each cell before
its auto request, a run made with --own-state does not (its JSON's args say which).

Arm k at text position p: the first recorded round of k with its anchor at or after p (tokens capped by
what is left), its ms the median over the run of that variant's rounds of the same kind (block; a plain
burst's tokens) after a request's first - the GPU's drift out, which otherwise swings one cell's replay by
several % between rules that differ by a round (--raw: each round its own recorded ms) - plus, on the
request's first round, X + the arm's `first`, and DFlash's window when DFlash first drafts in the request.
A shadow draft of DFlash at p is scored with that round's kept drafts.

Per cell: auto / best fixed variant (the gate's criterion; tok/s from the traces' round times, medians
over the cell's requests), for the run as measured (its own round times) and for each rule replayed, and
the arm rule's ceiling (the faster of DFlash and the head arm alone / best: what no arm rule can beat).
--requests: per request. At the end: cells >= 0.97, the median and worst cell, and per rule over every
request (each against its own round's best fixed variant) the geometric mean and the count below 0.90.
Calibration (iteration 1's rule, auto-arms f35a645, on its own five GPU runs, 28 cells): replayed 12 cells
>= 0.97, median cell 0.962 (--raw: 11, 0.961), measured 11, 0.966; a cell within +-0.03 typically, up to
0.08 (the rule's choices are chaotic: one round's luck moves a trial): read differences between rules
smaller than that per cell as noise.

What it can predict: what each rule's decisions cost on these texts: rounds on the slower arm, shadow
drafts, DFlash's window, switch catch-ups, and how a class's state carries from one request to the next.
What it cannot: GPU drift and round-time noise beyond the recorded rounds' own; acceptance from an anchor
the alone run did not draft from (the next recorded round stands in: right in distribution, not round by
round; the texts of auto and of the alone runs part after a near-tie, 60-1023 tokens in); the head's gate
state after a switch (the head arm's rounds are those of the head alone, whose depth table never saw
DFlash rounds); lookup rounds (auto drafts by prompt lookup too, 1-4 % of its tokens: not replayed); the
split of DFlash's first-round extra between its deferred prefill share and its window draft (a rule that
starts on the head pays the head's `first` + X on its first round and DFlash's `first` - X at DFlash's first
draft: X taken as DFlash's deferred share, as it is the head's when DFlash starts).

  python3 scripts/perf/mtp/arms_sim.py RUN.json [RUN2.json ...] [--rule NAME=REV|PATH ...] [--requests]
      [--set Class.NAME=json ...] [--raw] [--cells A,B] [--verbose CELLS [--round N]]
  (default rules: old = integ3's mtp.py, it1 = auto-arms', new = this tree's)
"""
import argparse
import bisect
import json
import math
import os
import statistics as st
import subprocess
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
MTP = os.path.join(ROOT, "src", "worker", "qwen_worker", "mtp.py")
RULES = ("old=integ3", "it1=f35a645", f"new={MTP}")


def load_rule(spec):
    """NAME=REV|PATH -> (name, the module mtp.py with its package imports stubbed: no MLX needed)."""
    name, src = spec.split("=", 1)
    if os.path.exists(src):
        text = open(src).read()
    else:
        text = subprocess.run(["git", "-C", ROOT, "show", f"{src}:src/worker/qwen_worker/mtp.py"],
                              check=True, capture_output=True, text=True).stdout
    for a, b in (("import mlx.core as mx", "mx = None"),
                 ("from . import config as cfg", "cfg = None"),
                 ("from .config import log", "log = None"),
                 ("from .kernels import _rows_linear", "_rows_linear = None")):
        text = text.replace(a, b)
    mod = types.ModuleType(f"rule_{name}")
    exec(compile(text, f"rule_{name}", "exec"), mod.__dict__)
    return name, mod


class Arm:
    """One variant's rounds of one request: (anchor, tokens, ms, block, kept)."""

    def __init__(self, o, steady=None):
        """`steady`: {(block, tokens of a plain burst or 0): ms} - every round after the first takes its
        kind's median over the run instead of its own time (the GPU's drift out)."""
        self.r, p = [], 0
        for x in o["trace"]:
            n = len(x[7])
            self.r.append((p, n, x[4], x[1], x[2]))
            p += n
        self.anchors = [x[0] for x in self.r]
        self.tokens = p
        b0 = self.r[0][3]
        same = [x[2] for x in self.r[1:] if x[3] == b0] or [x[2] for x in self.r[1:]]
        self.first = max(0.0, self.r[0][2] - st.median(same)) if same else 0.0
        if steady:
            self.r = [(a, n, steady.get(_kind(bs, n), ms) + (self.first if i == 0 else 0.0), bs, hit)
                      for i, (a, n, ms, bs, hit) in enumerate(self.r)]


    def at(self, p, left):
        i = min(bisect.bisect_left(self.anchors, p), len(self.r) - 1)
        _, n, ms, bs, hit = self.r[i]
        if i == 0:
            ms -= self.first
        n = max(1, min(n, left))
        return n, ms, bs, min(hit, max(0, n - 1)) if bs > 1 else 0

    def ms(self):
        return sum(x[2] for x in self.r)


def _kind(bs, n):
    return bs, (n if bs == 1 else 0)


def steady_times(reqs):
    """{variant: {(block, burst tokens): the median ms of its rounds after a request's first}}."""
    out = {}
    for (_, _, v), o in reqs.items():
        for x in (o.get("trace") or [])[1:]:
            if x[0] in ("dflash", "mtp"):
                out.setdefault(v, {}).setdefault(_kind(x[1], len(x[7])), []).append(x[4])
    return {v: {k: st.median(xs) for k, xs in d.items()} for v, d in out.items()}


def costs(d, reqs):
    """(X, shadow ms at 0 fed, ms per fed position, the head's catch-up after DFlash) from the run's auto
    requests."""
    xs, sh, after = [], [], []
    for (rnd, key, v), o in reqs.items():
        if v != "auto" or not o.get("trace"):
            continue
        tr = o["trace"]
        dl = reqs.get((rnd, key, "dflash"))
        if dl and tr[0][0] == "dflash" and dl["trace"][0][0] == "dflash":
            xs.append(tr[0][4] - dl["trace"][0][4])
        base = {}
        for i, r in enumerate(tr):
            if i and r[0] == "mtp" and r[1] > 1 and tr[i - 1][0] == "mtp" and not r[6] and not tr[i - 1][6]:
                base.setdefault(r[1], []).append(r[4])
        base = {b: st.median(v) for b, v in base.items() if len(v) >= 3}
        for i, r in enumerate(tr):
            if not i or r[0] != "mtp" or r[1] not in base:
                continue
            if tr[i - 1][0] == "mtp" and r[6]:
                sh.append((r[5], r[4] - base[r[1]]))
            elif tr[i - 1][0] == "dflash" and not r[6]:
                after.append(r[4] - base[r[1]])
    X = max(0.0, st.median(xs)) if xs else 0.0
    if len(sh) < 3:
        return X, 17.0, 0.0, (max(0.0, st.median(after)) if after else 3.0)
    n = len(sh)
    mx_, my = sum(f for f, _ in sh) / n, sum(y for _, y in sh) / n
    sxx = sum((f - mx_) ** 2 for f, _ in sh)
    b = max(0.0, sum((f - mx_) * (y - my) for f, y in sh) / sxx) if sxx else 0.0
    a = max(0.0, st.median([y - b * f for f, y in sh]))
    return X, a, b, (max(0.0, st.median(after)) if after else 3.0)


def simulate(rule, clock, D, H, N, cost, prompt, log=None):
    """One request of N tokens after the first -> (ms, stats)."""
    X, sh0, shb, catch = cost
    C = rule.Chooser
    ch = C(("dflash", "mtp"), mtp=object(), clock=clock)
    p, t, prev, cold, since_d, first = 0, 0.0, None, True, prompt, True
    late = D.first                              # DFlash's first draft after the request's first round
    s = dict(dflash=0, mtp=0, shadows=0, dtok=0)
    timed = None
    while p < N:
        if timed is not None:
            kind, ms, arm, tok, shs, steps = timed
            if shs:
                base = clock.ms(kind)
                if base is not None and hasattr(ch, "charge"):
                    ch.charge(shs, ms - base * steps)
            else:
                clock.add(kind, ms / steps)
                ch.timed(arm, tok, ms)
            timed = None
        k = ch.pick(None, t)
        shs = ch.shadows()
        left = N - p
        if k == "dflash":
            n, ms, bs, hit = D.at(p, left)
            drafted = bs - 1
            if first:
                ms += D.first + X
            elif cold:
                ms += late
            cold, since_d = False, 0
            s["dtok"] += n
        else:
            n, ms, bs, hit = H.at(p, left)
            drafted = bs - 1
            if first:                           # (X: DFlash's deferred share, out of its first draft)
                ms += H.first + X
                late = max(0.0, D.first - X)
            elif prev == "dflash":
                ms += catch
        warm = True
        for x in shs:
            ms += sh0 + shb * since_d
            if cold:
                ms += late
                warm = False
            cold, since_d = False, 0
        if log is not None and not log:
            log.append(f"    table {[tuple(round(float(v), 2) for v in e) for e in getattr(clock, 'dh', [])]}")
        if log is not None:
            r = getattr(ch, "r", None) or {}
            log.append(f"    {p:4d} {k:6s} tok {n} {ms:6.1f} ms sh {shs} "
                       + " ".join(f"{x} {v * 1000:.1f}" for x, v in r.items())
                       + (" probe" if getattr(ch, "probe", False) else "")
                       + (f" out {sorted(ch.out)}" if getattr(ch, "out", None) else "")
                       + (f" {ch.why}" if getattr(ch, "why", None) else "")
                       + (" p %.2f+-%.2f m %d" % ch.keep() if hasattr(ch, "keep") else ""))
        s[k] += 1
        s["shadows"] += len(shs)
        if k == "mtp" and drafted == 0:
            ch.done(0, 0, True, shs, steps=n)
        else:
            ch.done(hit, drafted, True, shs)
        for x in shs:
            _, _, dbs, dhit = D.at(p, 10 ** 9)
            ch.sample(x, dhit, dbs - 1)
        if prev == k and warm and not first:
            kind = "dflash" if k == "dflash" else ("mtp", drafted)
            timed = (kind, ms, k, n, list(shs), n if k == "mtp" and drafted == 0 else 1)
        prev, first = k, False
        p += n
        since_d += n
        t += ms
    if hasattr(ch, "close"):
        ch.close()
    s["switches"] = ch.switches
    s["trials"] = getattr(ch, "trials", 0)
    return t, s


def run_file(path, rules, head, show_requests, cells_only=None, verbose=None, raw=False):
    d = json.load(open(path))
    reqs = {(o["round"], o["key"], o["variant"]): o for o in d["speed"]}
    sts = {} if raw else steady_times(reqs)

    def Arm_(o):
        return Arm(o, sts.get(o["variant"]))
    own = bool(d["args"].get("own_state"))
    fixed = sorted({v for (_, _, v), o in reqs.items() if v not in ("auto", "plain") and o.get("trace")})
    if head not in fixed:
        raise SystemExit(f"{path}: no traced {head} requests")
    cost = costs(d, reqs)
    order = [(o["round"], o["key"]) for o in d["speed"] if o["variant"] == "auto"]
    keys = list(dict.fromkeys(k for _, k in order))
    print(f"\n### {os.path.basename(path)} ({'own' if own else 'shared'} state; head arm {head}; fixed: "
          f"{', '.join(fixed)})\ncosts: X {cost[0]:.0f} ms, shadow draft {cost[1]:.1f} ms + {cost[2]:.3f} ms per "
          f"position fed, the head's catch-up after DFlash {cost[3]:.1f} ms")

    def tps(o, rawt=False):
        a = Arm(o) if rawt else Arm_(o)
        return a.tokens / a.ms()

    res = {}                                    # key -> name -> [(tps, stats, rnd)]
    for name, rule in rules.items():
        root = rule.Clock()
        clocks = {}
        for rnd, key in order:
            tag = (0, key.endswith("@s"), False)
            if tag not in clocks:               # the warm-up: the mode's first cell, warm_tokens
                clocks[tag] = root.at(tag)
                wk = next(k for k in keys if k.endswith("@s") == tag[1])
                Do, Ho = reqs.get((0, wk, "dflash")), reqs.get((0, wk, head))
                if Do and Ho:
                    D, H = Arm_(Do), Arm_(Ho)
                    simulate(rule, clocks[tag], D, H, min(64, D.tokens, H.tokens), cost, Do["prompt"])
            ck = clocks[tag]
            Do, Ho = reqs.get((rnd, key, "dflash")), reqs.get((rnd, key, head))
            if Do is None or Ho is None:
                continue
            D, H = Arm_(Do), Arm_(Ho)
            if not own:
                for v in fixed:
                    o = reqs.get((rnd, key, v))
                    if o is None:
                        continue
                    for x in o["trace"][1:]:
                        if x[0] == "dflash":
                            ck.add("dflash", x[4])
                        elif x[0] == "mtp" and x[1] > 1:
                            ck.add(("mtp", x[1] - 1), x[4])
            N = min(D.tokens, H.tokens)
            log = [] if verbose and key in verbose[0] and (verbose[1] is None or verbose[1] == rnd) else None
            ms, s = simulate(rule, ck, D, H, N, cost, Do["prompt"], log)
            if log is not None:
                print(f"== {name} r{rnd} {key}\n" + "\n".join(log))
            res.setdefault(key, {}).setdefault(name, []).append((N / ms, s, rnd))
    out = {}
    print(f"{'cell':12s} {'ceiling':>8s} {'measured':>9s} " + " ".join(f"{n:>7s}" for n in rules)
          + "   (auto / best fixed; per request with --requests)")
    for key in keys:
        if cells_only and key not in cells_only:
            continue
        best = max(st.median([tps(o) for (r, k, v), o in reqs.items() if k == key and v == f]) for f in fixed)
        ceil = max(st.median([tps(o) for (r, k, v), o in reqs.items() if k == key and v == f])
                   for f in ("dflash", head))
        meas = [tps(o, True) for (r, k, v), o in reqs.items() if k == key and v == "auto" and o.get("trace")]
        rbest = max(st.median([tps(o, True) for (r, k, v), o in reqs.items() if k == key and v == f]) for f in fixed)
        row = {n: st.median([x for x, _, _ in res[key][n]]) / best for n in rules}
        row["measured"] = st.median(meas) / rbest if meas else float("nan")
        row["ceiling"] = ceil / best
        out[key] = row
        for n in rules:                         # each request against its own round's best fixed variant
            row[n + "/req"] = [x / max(tps(reqs[(r, key, f)]) for f in fixed if (r, key, f) in reqs)
                               for x, _, r in res[key][n]]
        print(f"{key:12s} {row['ceiling']:8.3f} {row['measured']:9.3f} " + " ".join(f"{row[n]:7.3f}" for n in rules))
        if show_requests:
            for i in range(len(res[key][next(iter(rules))])):
                rnd = res[key][next(iter(rules))][i][2]
                Do, Ho = reqs[(rnd, key, "dflash")], reqs[(rnd, key, head)]
                b = max(tps(reqs[(rnd, key, f)]) for f in fixed if (rnd, key, f) in reqs)
                m = reqs.get((rnd, key, "auto"))
                rb = max(tps(reqs[(rnd, key, f)], True) for f in fixed if (rnd, key, f) in reqs)
                parts = [f"r{rnd} D/H {tps(Do) / tps(Ho):.2f} meas {tps(m, True) / rb if m else float('nan'):.3f}"]
                for n in rules:
                    x, s, _ = res[key][n][i]
                    parts.append(f"{n} {x / b:.3f} d{s['dflash']}/h{s['mtp']} sh{s['shadows']} sw{s['switches']}"
                                 f" tr{s['trials']}")
                print("      " + " | ".join(parts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+")
    ap.add_argument("--rule", action="append", default=[], help="NAME=REV|PATH (repeatable; default: "
                    + ", ".join(RULES) + ")")
    ap.add_argument("--head", default="mtp0+q", help="the head-alone variant whose rounds are auto's head arm")
    ap.add_argument("--set", action="append", default=[],
                    help="a what-if on the last rule: Class.NAME=json value (e.g. Chooser.PROBE=4), repeatable")
    ap.add_argument("--requests", action="store_true")
    ap.add_argument("--raw", action="store_true", help="each round its recorded time (default: its kind's median "
                    "over the run, the GPU's drift out; `measured` is always the run's own)")
    ap.add_argument("--cells", default="")
    ap.add_argument("--verbose", default="", help="cells whose requests print every round (with --round)")
    ap.add_argument("--round", type=int, default=None)
    a = ap.parse_args()
    rules = dict(load_rule(s) for s in (a.rule or RULES))
    last = rules[list(rules)[-1]]
    for kv in a.set:
        name, v = kv.split("=", 1)
        cls, attr = name.split(".")
        setattr(getattr(last, cls), attr, json.loads(v))
    cells = set(a.cells.split(",")) if a.cells else None
    verbose = (set(a.verbose.split(",")), a.round) if a.verbose else None
    tot = {}
    for path in a.json:
        for key, row in run_file(path, rules, a.head, a.requests, cells, verbose, a.raw).items():
            for n, x in row.items():
                if n.endswith("/req"):
                    tot.setdefault(n, []).extend(x)
                else:
                    tot.setdefault(n, []).append(x)
    names = ["ceiling", "measured"] + list(rules)
    print("\ncells >= 0.97: " + ", ".join(f"{n} {sum(x >= 0.97 for x in tot[n])} of {len(tot[n])}" for n in names)
          + "\nmedian cell:   " + ", ".join(f"{n} {st.median(tot[n]):.3f}" for n in names)
          + "\nworst cell:    " + ", ".join(f"{n} {min(tot[n]):.3f}" for n in names)
          + "\nrequests:      " + ", ".join(
              f"{n} {len(tot[n + '/req'])}: geomean {math.exp(st.mean(math.log(x) for x in tot[n + '/req'])):.3f},"
              f" < 0.90 {sum(x < 0.9 for x in tot[n + '/req'])}" for n in rules))


if __name__ == "__main__":
    main()
