"""qwen4_moe (the Qwen4-35B-A3B architecture: GDN / QSA layers with a sparse
attention indexer, the n-gram embedding (PLE) on layer 1, 4 hyper-connection
streams) through the scheduler, on a tiny random model (CPU): a lone row
answers exactly as mlx-vlm's own greedy loop."""
import mlx.core as mx
import pytest

import worker
from conftest import (IM_START, Cold, check_cold, library_greedy, prompts, request, run, same,
                      scheduler)
from test_prompt_cache import conversation, small  # noqa: F401

N = 24
# 10: the indexer goes sparse during decode (past 16 keys); the others
# prefill past it, in one slab or several
LENGTHS = (10, 37, 120, 300)


def answer(lm, ids, n=N, **kw):
    toks, _, end = run(scheduler(lm, max_batch=1, **kw), [request(ids, n, "q")])["q"]
    assert end[0] == "done", end
    return toks


@pytest.fixture(params=["one-slab", "slabs-of-8"])
def slabs(request, monkeypatch):
    """The prompt prefilled in one slab, or in slabs of 8 (a message start
    >= 4 past the previous cut cuts too)."""
    monkeypatch.setattr(worker, "PROMPT_CACHE", False)
    if request.param == "slabs-of-8":
        monkeypatch.setattr(worker, "PREFILL_STEP", 8)
        monkeypatch.setattr(worker, "PREFILL_MIN_STEP", 4)
    return request.param


@pytest.fixture(params=["qwen4", "qwen4_q6"])
def model(request):
    """fp32, and the quantized fp16 model with a 6-bit head."""
    return request.getfixturevalue(request.param)


def test_lone_row_equals_library(model, slabs):
    """B = 1, prompt cache off: the scheduler's tokens are the library's
    greedy tokens."""
    for n in LENGTHS:
        ids = prompts([n], seed=n)[0]
        assert answer(model, ids) == library_greedy(model, ids, N), (slabs, n)


# --- QWEN_FP16 with the n-gram table on SSD (ple_storage) -----------------------
@pytest.fixture(scope="module")
def ssd_ckpt(tmp_path_factory):
    """A tiny quantized qwen4_moe checkpoint on disk as the conversion writes
    it (4-bit group-64 weights, the n-gram table's shards 4-bit group-32, in a
    shard of their own, bf16 scales), and its copy with the table left on SSD
    (mlx-vlm's prepare_external_ple_model: a ple_storage manifest) -> (the
    resident checkpoint's dir, the SSD one's)."""
    import dataclasses
    import json
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.models import qwen4_moe as q4m
    from mlx_vlm.models.qwen4_exp import ple_storage
    from mlx_vlm.models.qwen4_moe.config import TextConfig as Q4TextConfig
    from conftest import EOS, Q4
    root = tmp_path_factory.mktemp("q4ckpt")
    src, dst = root / "src", root / "ssd"
    src.mkdir()
    vision = dict(model_type="qwen4_moe_vision", depth=1, hidden_size=32, intermediate_size=64,
                  num_heads=2, out_hidden_size=128, patch_size=16, spatial_patch_size=16,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64,
                  in_channels=3, deepstack_visual_indexes=[])
    conf = dict(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"],
                text_config=dataclasses.asdict(Q4TextConfig(**Q4)), vision_config=vision,
                eos_token_id=[EOS], image_token_id=500, video_token_id=501,
                vision_start_token_id=502, vision_end_token_id=503, tie_word_embeddings=False)
    mx.random.seed(0)
    model = q4m.Model(q4m.ModelConfig.from_dict(json.loads(json.dumps(conf))))
    model.apply(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a)
    q = {"group_size": 64, "bits": 4, "mode": "affine"}

    def pred(p, m):
        if not hasattr(m, "to_quantized") or p.startswith("vision_tower"):
            return False
        if ".ple.ple_embedding.ngram_embedding.shards." in p:
            q[p] = {"bits": 4, "group_size": 32, "mode": "affine"}
            return q[p]
        return m.weight.shape[-1] % 64 == 0
    nn.quantize(model, group_size=64, bits=4, class_predicate=pred)
    mx.eval(model.parameters())
    w = dict(tree_flatten(model.parameters()))
    names = {k: "model-0000%d-of-00002.safetensors" % (1 if ".ngram_embedding." in k else 2)
             for k in w}
    for f in set(names.values()):
        mx.save_safetensors(str(src / f), {k: v for k, v in w.items() if names[k] == f})
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": names}))
    conf["quantization"] = conf["quantization_config"] = q
    (src / "config.json").write_text(json.dumps(conf))
    ple_storage.prepare_external_ple_model(str(src), str(dst), cache_rows=0)
    return src, dst


def _forward(lm, ids):
    """-> (logits fp32, the decoder's output, the caches) of one prefill call."""
    lm._position_ids = lm._rope_deltas = None
    cache = lm.make_cache()
    h = lm.model(mx.array([ids]), cache=cache)
    logits = lm(mx.array([ids[-1:]]), cache=cache).logits[0, -1].astype(mx.float32)
    mx.eval(h, logits)
    return logits, h, cache


def test_fp16_cast_with_table_on_ssd(ssd_ckpt):
    """The n-gram table on SSD gives bf16 rows; after the engine's fp16 cast
    they come out fp16, so the residual stream, the QSA K/V and indexer keys
    and the PLE conv window stay fp16 (no silent promotion to fp32), and the
    logits match the bf16 model's within half precision."""
    from pathlib import Path
    from mlx_vlm.utils import load_model
    src, dst = ssd_ckpt
    ids = prompts([60], seed=3)[0]
    ref = load_model(Path(dst)).language_model
    table = ref.model.layers[1].ple.ple_embedding.ngram_embedding
    assert type(table).__name__ == "QuantizedMMapNGramEmbedding"
    assert table(mx.array([[5, 6]])).dtype == mx.bfloat16       # what the cast must fix
    want, _, _ = _forward(ref, ids)

    lm = load_model(Path(dst)).language_model
    assert worker._fp16_cast(lm) == 1
    got, h, cache = _forward(lm, ids)
    assert h.dtype == mx.float16
    for c in cache:
        if hasattr(c, "cache"):                                 # GDN conv state (+ PLE window)
            assert c.cache[0].dtype == mx.float16
            assert c.cache[1].dtype == mx.float32               # the delta-rule state: fp32 by design
            if len(c.cache) == 4:
                assert c.cache[2].dtype == mx.float16 and c.cache[3].dtype == mx.int64
        else:
            assert c.keys.dtype == c.values.dtype == c.index_keys.dtype == mx.float16
    scale = mx.abs(want).max().item()
    assert mx.abs(got - want).max().item() <= 0.02 * scale

    # the resident table under the same cast: the same rows, fp16 scales
    res = load_model(Path(src)).language_model
    assert worker._fp16_cast(res) == 0
    assert mx.abs(_forward(res, ids)[0] - got).max().item() <= 0.02 * scale


# --- sizing -----------------------------------------------------------------------
def test_sizing_counts_indexer_and_ple_state(qwen4_q6):
    """Per token: K/V + the QSA indexer's raw keys, positions and block
    summaries; per row: the GDN states + the PLE layer's conv window and
    n-gram context: what the caches of an fp16 prefill hold, byte for byte."""
    lm = qwen4_q6
    L = 64                                       # whole indexer blocks
    cache = lm.make_cache()
    lm._position_ids = lm._rope_deltas = None
    lm(mx.array(prompts([L], seed=2)), cache=cache)
    kv = idx = rec = 0
    for c in cache:
        if hasattr(c, "cache"):
            mx.eval(c.cache)
            rec += sum(a.nbytes for a in c.cache)
        else:
            mx.eval(c.keys, c.values, c.index_keys, c.index_position_ids, c.index_block_keys)
            kv += c.keys[..., :L, :].nbytes + c.values[..., :L, :].nbytes
            idx += c.index_keys.nbytes + c.index_position_ids.nbytes + c.index_block_keys.nbytes
    assert worker._index_token_bytes(lm) * L == idx
    assert worker._kv_token_bytes(lm, 0) * L == kv + idx
    assert worker._kv_token_bytes(lm, 8) == int(kv // L // 2 * (1 + 4 / 64)) + idx // L
    assert worker._gdn_row_bytes(lm) == rec
    sched = scheduler(lm, max_batch=1)
    assert (sched.kv_fp16, sched.gdn_row) == (worker._kv_token_bytes(lm, 0), rec)


def test_sizing_qwen3_5_unchanged(dense, moe):
    for lm in (dense, moe):
        assert worker._index_token_bytes(lm) == 0
        assert [worker._kv_token_bytes(lm, b) for b in (0, 4, 8)] == [1024, 288, 544]
        assert worker._gdn_row_bytes(lm) == 411648


# --- prompt cache ---------------------------------------------------------------
@pytest.fixture
def pcache(small):
    """The prompt cache as test_prompt_cache.py runs it (slabs of 8, message
    starts cut, a stride of 16, reply KV off)."""
    return small


def turns(sched, prompts_, n=N):
    """The prompts one after another through `sched` -> [(tokens, reused)]."""
    out = []
    for i, ids in enumerate(prompts_):
        r = request(ids, n, f"t{i}")
        toks, _, end = run(sched, [r])[r.id]
        assert end[0] == "done", end
        out.append((toks, r.reused))
    return out


def test_conversation_hits_equal_library(model, pcache):
    """A chat turn by turn: the first is cold, every later one resumes from
    the previous turn's entry (its checkpoints, the PLE layer's four arrays
    with the GDN states, the indexer's keys / positions with the K/V), and
    every turn answers as the library's greedy loop."""
    lm = model
    convo = conversation(4, 50, system=40)
    sched = scheduler(lm, max_batch=1)
    got = turns(sched, convo)
    assert got[0][1] == 0 and all(r > 0 for _, r in got[1:]), [r for _, r in got]
    for ids, (toks, _) in zip(convo, got):
        assert toks == library_greedy(lm, ids, N), len(ids)
    (e,) = sched.eng._pcache.entries                 # one chain, every turn absorbed
    assert len(e.chain) >= 2 and len(e.chain[0][0].kv[0]) == 4


def test_hit_mid_prompt_at_a_checkpoint(qwen4, pcache):
    """A sibling prompt that diverges inside an entry resumes at the entry's
    deepest checkpoint below the divergence (not its end) and answers as
    the library."""
    lm = qwen4
    a = [IM_START] + prompts([150], seed=7)[0]
    sched = scheduler(lm, max_batch=1)
    turns(sched, [a])
    (e,) = sched.eng._pcache.entries
    k = 101
    b = a[:k] + prompts([30], seed=8)[0]
    (toks, reused), = turns(sched, [b])
    assert reused == max(p for p in e.ckpts if p <= k) and 0 < reused < len(e.ids)
    assert reused in worker._bounds(b, IM_START)
    assert toks == library_greedy(lm, b, N)


def test_restore_is_the_cold_prefill(qwen4, pcache):
    """Every resumable position of every entry restores the cold prefill's
    caches bit for bit: K/V, the indexer's keys and positions, the GDN and
    PLE arrays (conftest.same)."""
    convo = conversation(3, 60, system=30)
    sched = scheduler(qwen4, max_batch=1)
    turns(sched, convo + [convo[1][:57] + prompts([20], seed=9)[0]], n=2)
    pc = sched.eng._pcache
    assert len(pc.entries) == 2
    assert check_cold(pc, Cold(qwen4)) >= 6


def test_block_summaries_recomputed_after_restore(qwen4, pcache):
    """A restored cache holds no indexer block summaries; the next forward
    rebuilds them all at once from the restored keys, bit for bit what the
    cold prefill built slab by slab (and the rest of the cache too)."""
    lm = qwen4
    ids = [IM_START] + prompts([90], seed=11)[0]
    sched = scheduler(lm, max_batch=1)
    turns(sched, [ids], n=1)
    (e,) = sched.eng._pcache.entries
    p = max(e.ckpts)
    bounds = [b for b in worker._bounds(ids, IM_START) if b <= p]
    assert p in bounds and p // 4 > lm.model.layers[3].self_attn.indexer.block_topk

    lm._position_ids = lm._rope_deltas = None
    cold = lm.make_cache()
    for x, y in zip([0] + bounds, bounds):            # the cold run's slabs up to p
        lm(mx.array([ids[x:y]]), cache=cold)
    q = p + 12                                        # a slab past it (another prompt's)
    ext = ids[:p] + prompts([12], seed=12)[0]
    warm = sched.eng._pcache.restore(e, p, first=q - p)
    assert all(c.index_block_keys is None for c in warm if not hasattr(c, "cache"))
    for c in (cold, warm):
        lm._rope_deltas = mx.zeros((1, 1), dtype=mx.int32)
        lm(mx.array([ext[p:q]]), cache=c)
    assert same(cold, warm)
    for x, y in zip(cold, warm):
        if not hasattr(x, "cache"):
            assert x.index_block_keys.shape[2] == q // 4
            assert mx.array_equal(x.index_block_keys, y.index_block_keys).item()


def test_segment_estimate_and_bytes(qwen4, pcache):
    """The store's size estimate counts the indexer's keys and positions
    exactly as the segment holds them; the entry's bytes are its arrays."""
    ids = [IM_START] + prompts([70], seed=12)[0]
    sched = scheduler(qwen4, max_batch=1)
    turns(sched, [ids], n=1)
    (e,) = sched.eng._pcache.entries
    cache = sched.eng._pcache.restore(e, len(e.ids))
    est = worker._Seg.estimate(cache, 10, len(e.ids))
    seg = worker._Seg.copy_from(cache, 10, len(e.ids))
    assert est == seg.nbytes
    per = sum(c.keys.nbytes // c.keys.shape[-2] + c.values.nbytes // c.values.shape[-2]
              + c.index_keys.nbytes // c.offset + c.index_position_ids.nbytes // c.offset
              for c in cache if not hasattr(c, "cache"))
    assert seg.nbytes == per * (len(e.ids) - 10)
    assert e.nbytes == sum(a.nbytes for a in e.arrays)


def test_unsupported_paths_refuse(qwen4, pcache, monkeypatch, caplog):
    """Not built for the indexer's state: reply KV and preemption stores (the
    row's KV past its prompt), one KV copy, quantized KV. They stay off or
    refuse with a log line; the answers stay right."""
    import logging
    caplog.set_level(logging.DEBUG, logger="qwen.worker")
    monkeypatch.setattr(worker, "PROMPT_CACHE_REPLY", True)
    monkeypatch.setattr(worker, "PROMPT_CACHE_MOVE", True)
    convo = conversation(2, 70, system=30)
    sched = scheduler(qwen4, max_batch=1)
    assert sched.indexed and not sched._move_on()
    assert "attention caches without indexer state" in sched.move_state()
    got = turns(sched, convo)
    assert [t for t, _ in got] == [library_greedy(qwen4, ids, N) for ids in convo]
    assert all(e.reply is None for e in sched.eng._pcache.entries)
    assert "not built for a sparse-attention indexer's cache" in caplog.text

    # quantized KV past the start: the prompt's entry is refused at the store
    caplog.clear()
    sched = scheduler(qwen4, max_batch=1, kv_bits=8, kv_start=16)
    ids = [IM_START] + prompts([60], seed=13)[0]
    turns(sched, [ids], n=4)
    assert not sched.eng._pcache.entries
    assert "quantized KV is not supported for a sparse-attention indexer's cache" in caplog.text


def test_qwen3_5_is_not_indexed(dense):
    sched = scheduler(dense, max_batch=1)
    assert not sched.indexed
    cache = dense.make_cache()
    assert not worker._indexed(cache)


# --- batching -----------------------------------------------------------------
def test_rows_equal_solo(model):
    """B >= 2: rows of different lengths (a 1-token prompt with no state yet,
    one that goes sparse during decode, longer ones), one joining a running
    batch and rows ending at different steps (stack, concat, take, split of
    the 4-array PLE state; per-row sparse attention) answer as they do alone."""
    assert worker._install_rows_attention(model)
    spec = [("a", prompts([1], seed=20)[0], 18), ("b", prompts([9], seed=21)[0], 30),
            ("c", prompts([40], seed=22)[0], 12), ("d", prompts([130], seed=23)[0], 24)]
    solo = {rid: answer(model, ids, n) for rid, ids, n in spec}
    reqs = [request(ids, n, rid) for rid, ids, n in spec]
    sched = scheduler(model, max_batch=3)
    batch = []
    out = run(sched, reqs, arrive={6: [reqs[3]]}, on_tick=lambda t, s: batch.append(len(s.rows)))
    assert max(batch) == 3
    for rid, _, _ in spec:
        assert out[rid][0] == solo[rid], rid


def test_rows_with_prompt_cache(qwen4, pcache):
    """Two chats decoding side by side, each turn resuming from its own
    previous entry: every answer is the library's."""
    assert worker._install_rows_attention(qwen4)
    a, b = conversation(3, 80, system=30), conversation(3, 90, system=24)
    sched = scheduler(qwen4, max_batch=2)
    for i, (x, y) in enumerate(zip(a, b)):
        rs = [request(x, N, f"a{i}"), request(y, N, f"b{i}")]
        out = run(sched, rs)
        assert out[f"a{i}"][0] == library_greedy(qwen4, x, N)
        assert out[f"b{i}"][0] == library_greedy(qwen4, y, N)
        assert i == 0 or all(r.reused > 0 for r in rs)
    assert len(sched.eng._pcache.entries) == 2
