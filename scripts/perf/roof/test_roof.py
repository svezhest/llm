"""CPU-only checks of roof.py (no MLX, no GPU).

Run from the repo root:
  python3 scripts/perf/roof/test_roof.py      (or: pytest scripts/perf/roof)
Tests that need the weights dirs or the bench's raw JSON skip without them.
"""
import contextlib
import io
import os
import statistics
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roof  # noqa: E402

HAVE_WEIGHTS = all(os.path.isdir(os.path.join(roof.WEIGHTS, roof.MODELS[k][0])) for k in ("9b", "27b"))


class Shapes(unittest.TestCase):
    def setUp(self):
        self.m9, self.m27 = roof.Model("9b"), roof.Model("27b")

    def test_layer_counts(self):
        self.assertEqual((self.m9.n_fa, self.m9.n_gdn), (8, 24))
        self.assertEqual((self.m27.n_fa, self.m27.n_gdn), (16, 48))

    def test_kv_bytes_per_token_match_docs(self):
        # docs/models.md: 9B fp16 32 KiB/token, 27B q8 34 KiB/token
        self.assertEqual(self.m9.kv_token_bytes(0), 32 * 1024)
        self.assertEqual(self.m27.kv_token_bytes(8), 34 * 1024)
        self.assertEqual(self.m27.kv_token_bytes(0), 64 * 1024)

    def test_kv_fp16_below_quantized_start(self):
        self.assertEqual(self.m27.kv_bytes(4999), 4999 * 64 * 1024)
        self.assertEqual(self.m27.kv_bytes(5000), 5000 * 34 * 1024)
        self.assertEqual(self.m9.kv_bytes(10000), 10000 * 32 * 1024)

    def test_gdn_state(self):
        # 9B: 24 layers x (32 heads x 128 x 128 x 4 B + 3 x 8192 x 2 B)
        self.assertEqual(self.m9.gdn_row_bytes(), 24 * (32 * 128 * 128 * 4 + 3 * 8192 * 2))

    def test_linear_params(self):
        # 9B layer: MLP 3 x 4096 x 12288; q_proj doubled by the output gate
        mlp = 32 * 3 * 4096 * 12288
        gdn = 24 * (4096 * (2 * 16 * 128 + 32 * 128) + 4096 * 4096 + 2 * 4096 * 32 + 4096 * 4096)
        att = 8 * (4096 * 8192 + 2 * 4096 * 1024 + 4096 * 4096)
        self.assertEqual(self.m9.linear_params(head=False), mlp + gdn + att)
        self.assertEqual(self.m9.linear_params(True) - self.m9.linear_params(False), 4096 * 248320)

    @unittest.skipUnless(HAVE_WEIGHTS, "weights dirs not readable")
    def test_config_bits_match_headers(self):
        # the linears' bytes from the config's per-module bits agree with the
        # safetensors headers (the rest of the step bytes: norms, conv, A_log)
        for m in (self.m9, self.m27):
            step, src = m.weight_step_bytes()
            self.assertEqual(src, "safetensors headers")
            cfg = m.linear_bytes_from_config(head=True)
            self.assertLess(abs(step - cfg) / step, 1e-3, m.key)
            self.assertGreaterEqual(step, cfg)

    @unittest.skipUnless(HAVE_WEIGHTS, "weights dirs not readable")
    def test_27b_u4_step_bytes_match_profile(self):
        # docs/perf/2026-11-16/profile_27b.md: "The matmuls read 14.4 GB per step"
        step, _ = roof.Model("27b-u4").weight_step_bytes()
        self.assertAlmostEqual(step / roof.GB, 14.4, delta=0.05)


class Roofs(unittest.TestCase):
    def test_decode_roof_parts(self):
        m = roof.Model("9b")
        r = roof.decode_roof(m, [1000, 3000], 400e9, 10e12)
        w, _ = m.weight_step_bytes()
        self.assertEqual(r["bytes"], w + 4000 * 32 * 1024 + 4 * m.gdn_row_bytes())
        self.assertAlmostEqual(r["ms_bw"], r["bytes"] / 400e9 * 1e3)
        self.assertAlmostEqual(r["tok_s"], 2 / (max(r["ms_bw"], r["ms_fl"]) / 1e3))

    def test_flop_roof_takes_over_at_many_rows(self):
        m = roof.Model("9b")
        r1 = roof.decode_roof(m, [1024], 352e9, 9.5e12)
        r64 = roof.decode_roof(m, [1024] * 64, 352e9, 9.5e12)
        self.assertGreater(r1["ms_bw"], r1["ms_fl"])
        self.assertGreater(r64["ms_fl"], r64["ms_bw"])

    def test_prefill_attention_flops(self):
        m = roof.Model("9b")
        lin, att, gdn = roof.prefill_flops(m, 1)
        self.assertEqual(att, 4 * 16 * 256 * 8)
        _, att2, _ = roof.prefill_flops(m, 1000)
        self.assertEqual(att2, 4 * 16 * 256 * 8 * 1000 * 1001 / 2)
        self.assertEqual(lin, 2 * m.linear_params(head=False))

    def test_fit_recovers_exact_coefficients(self):
        a, b = 1.7e-3, 1.3e-8
        pts = [(S, a * S + b * S * S) for S in (2048, 8192, 32768, 81920)]
        fa, fb, res = roof.fit_ab(pts)
        self.assertAlmostEqual(fa / a, 1, places=9)
        self.assertAlmostEqual(fb / b, 1, places=9)
        self.assertTrue(all(abs(r[3]) < 1e-9 for r in res))


class Sources(unittest.TestCase):
    def test_every_measurement_names_an_existing_file(self):
        for key, rows in roof.MEASURED.items():
            for row in rows:
                src = row[-1]
                self.assertTrue(os.path.exists(os.path.join(roof.REPO, src)), f"{key}: {src}")

    def _raw(self, raw_dir, system, plan):
        pts = roof.bench_prefill_points(raw_dir, system, plan)
        if not pts:
            self.skipTest(f"no raw sessions in {raw_dir}")
        return pts

    def test_9b_prefill_points_match_raw(self):
        day = {}
        for plan in ("headline2",):
            for f in ("20261118-105704", "20261118-154941"):     # the two day sessions (h2b, h2c)
                pts = roof.bench_prefill_points(roof.B9RAW, f"{f}-ours9-plain", plan)
                for S, v in pts.items():
                    day.setdefault(S, []).extend(v)
        if not day:
            self.skipTest("no raw sessions")
        two_k = [t for S, v in day.items() if S in (2047, 2048) for t in v]
        self.assertEqual(len(two_k), 18)
        self.assertAlmostEqual(statistics.median(two_k), 3.50, delta=0.01)
        ctx = self._raw(roof.B9RAW, "ours9-plain", "ctx")
        ctx.update(self._raw(roof.B9RAW, "ours9-plain", "ctx80"))
        want = {(S, round(t, 2)) for S, t, _, _ in roof.MEASURED["prefill_9b_bench"] if S > 4096}
        got = {(S, round(t, 2)) for S, v in ctx.items() for t in v}
        self.assertTrue(want <= got, want - got)

    def test_27b_prefill_points_match_raw(self):
        plain = self._raw(roof.B27RAW, "20261117-072429-ours-oq4e-plain", "headline2")
        self.assertAlmostEqual(min(plain[2047]), 12.38, delta=0.005)
        auto = self._raw(roof.B27RAW, "ours-oq4e-auto", "ctx")
        self.assertIn(51.161, [round(t, 3) for t in auto[8192]])
        self.assertIn(279.76, [round(t, 2) for t in auto[32768]])


class Smoke(unittest.TestCase):
    def test_main_runs(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = roof.main([])
        self.assertIn("## 4. Cold prefill", buf.getvalue())
        self.assertIn("prefill_9b_bench", out["fits"])


if __name__ == "__main__":
    unittest.main()
