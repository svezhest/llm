"""oracle_sim.py on synthetic traces whose optimum is known by hand (CPU, no model).

  python3 -m pytest -q scripts/perf/mtp/test_oracle_sim.py     (or: python3 scripts/perf/mtp/test_oracle_sim.py)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_sim as O  # noqa: E402


def _trace(rounds, kind):
    """rounds: [(block, kept, ms)] -> trace rows (kind, block, kept, t0, ms, fed, shadows, tokens)."""
    out, tok = [], 0
    for bs, hit, ms in rounds:
        n = hit + 1 if bs > 1 else 1
        out.append((kind, bs, hit, 0.0, ms, 0, [], list(range(tok, tok + n))))
        tok += n
    return out


def _run(variants, plain_ms=20.0, n=16, catch=0.0):
    speed = []
    for v, tr in variants.items():
        toks = sum(len(x[7]) for x in tr)
        ms = sum(x[4] for x in tr)
        speed.append(dict(round=0, key="t", variant=v, n=toks + 1, tps=toks / ms * 1000.0, trace=tr, prompt=10))
    times = [i * plain_ms / 1000.0 for i in range(n + 1)]
    speed.append(dict(round=0, key="t", variant="plain", n=n + 1, tps=1000.0 / plain_ms, trace=None,
                      times=times, prompt=10))
    run = O.Run("", data=dict(model="synthetic-9b", args=dict(max_tokens=n), speed=speed))
    run.catch = catch                       # (no auto requests: the head's catch-up and flush set here)
    return run


def run_arm():
    """16 tokens. DFlash: one block keeping all 7 drafts (8 tokens), then 8 rounds keeping nothing; 60 ms a
    round. The head (mtp0+q, depth 1): every round keeps its draft (2 tokens), 30 ms. A plain step 20 ms.
    Fixed: DFlash 9 x 60 = 540 ms, the head 8 x 30 = 240 ms (the best), plain 320 ms. Optimum: DFlash's
    first block (60 ms, 8 tokens), then the head from position 8: 4 x 30 = 120 ms -> 180 ms."""
    d = _trace([(8, 7, 60.0)] + [(8, 0, 60.0)] * 8, "dflash")
    h = _trace([(2, 1, 30.0)] * 8, "mtp")
    return _run({"dflash": d, "mtp0+q": h})


def run_depth():
    """16 tokens. mtp3+q (50 ms): kept 3, 0, 3, 0, 3, 1 at anchors 0, 4, 5, 9, 10, 14 (300 ms, the best
    fixed). mtp1+q (30 ms): never keeps its draft (16 x 30 = 480 ms). Depth 2 interpolated: 40 ms. The head
    after plain steps pays its catch-up a = 5 ms. Optimum: depth 3 at 0, a plain step at 4, depth 3 (+5) at 5,
    a plain step at 9, depth 3 (+5) at 10, depth 1 at 14 (2 tokens, 30 ms, better than 2 plain steps + 5):
    50 + 20 + 55 + 20 + 55 + 30 = 230 ms."""
    h3 = _trace([(4, 3, 50.0), (4, 0, 50.0), (4, 3, 50.0), (4, 0, 50.0), (4, 3, 50.0), (4, 1, 50.0)], "mtp")
    h1 = _trace([(2, 0, 30.0)] * 16, "mtp")
    return _run({"mtp3+q": h3, "mtp1+q": h1}, catch=5.0)


def test_cost_model():
    run = run_arm()
    cc = run.cell("t")
    assert abs(cc.D - 60.0) < 1e-9 and abs(cc.H[1] - 30.0) < 1e-9
    assert abs(cc.P - 20.0) < 1e-6 and abs(cc.b - 20.0) < 1e-6
    rs = run.R[(0, "t", "mtp0+q")]
    assert abs(O.replay_fixed(cc, rs) - 16 / 240.0) < 1e-12
    # the verify curve B: drafter block 17 ms (no auto: the default shadow), V8 = 43, b = 20
    assert abs(cc.dblock(1, "B") - (17.0 + 20.0 + 23.0 / 7.0)) < 1e-9
    assert cc.dblock(3, "A") == cc.D


def test_arm_oracle():
    run = run_arm()
    cc = run.cell("t")
    arms = O.Arms(run, "t", 0)
    assert arms.N == 16
    for exact in (False, True):
        ms, s = O.oracle(arms, cc, "arm", exact)
        assert abs(ms - 180.0) < 1e-9, (exact, ms, s)
        assert s["D"] == 1 and s["H"] == {1: 4} and s["P"] == 0 and s["switches"] == 1
    ms, s = O.oracle(arms, cc, "blockA", True)  # DFlash + plain: the block, then 8 plain steps
    assert abs(ms - 220.0) < 1e-9 and s["P"] == 8
    row = O.cell_rows(run, "t", 8.0, 32, windows=(10 ** 6,))
    assert row["best"] == "mtp0+q"
    assert abs(row["arm"] - 240.0 / 180.0) < 1e-9
    assert abs(row["win1000000"] - 1.0) < 1e-9    # one window = the best fixed variant


def test_depth_oracle():
    run = run_depth()
    cc = run.cell("t")
    assert abs(cc.H[2] - 40.0) < 1e-9 and abs(cc.a - 5.0) < 1e-9
    arms = O.Arms(run, "t", 0)
    for exact in (False, True):
        ms, s = O.oracle(arms, cc, "depth", exact)
        assert abs(ms - 230.0) < 1e-9, (exact, ms, s)
        assert s["H"] == {3: 3, 1: 1} and s["P"] == 2
    ms, _ = O.window(run, "t", 0, cc, 10 ** 6)
    assert abs(ms - 300.0) < 1e-9


def test_predictor_is_causal():
    """The predictor never reads a round's outcome before choosing it: changing what a later round keeps
    leaves every earlier choice alone (the time up to that round is the same)."""
    run = run_depth()
    cc = run.cell("t")
    arms = O.Arms(run, "t", 0)
    ms, s = O.predict(arms, cc)
    assert ms > 0 and sum(s["H"].values()) + s["P"] > 0
    rs, an = arms.H["mtp3+q"]
    last = rs[-1]
    before = O.predict(arms, cc, N=last.a)[0]
    rs[-1] = O.Rnd(last.a, last.kind, last.bs, 0, last.ms, 1)
    assert O.predict(arms, cc, N=last.a)[0] == before


def test_rows_estimate_b1():
    """At B = 1 the estimate reproduces the lone row's round: tau(g) T(1) / h[g]."""
    rows = O.rows_estimate({"c": [0.5, 0.5, 0.5]}, {1: 35.0, 2: 45.0, 3: 50.0},
                           {"x": {1: 28.0, 2: 32.0, 8: 42.0, 16: 60.0}})
    for r in rows:
        if r["B"] == 1:
            tau = 1.0 + sum(0.5 ** k for k in range(1, r["g"] + 1))
            h = {1: 35.0, 2: 45.0, 3: 50.0}[r["g"]]
            assert abs(r["speedup"] - tau * 28.0 / h) < 1e-9


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
