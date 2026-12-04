# the library's own generate loop on the prompt of req1 (temperature 0)
import json, sys, time
import mlx.core as mx
from mlx_vlm import load, stream_generate
M = "weights/qwen4-35b-a3b-oq3e-ssd"
mx.set_wired_limit(22 * 2**30)
model, processor = load(M)
req = json.load(open(sys.argv[1]))
tok = processor.tokenizer
prompt = tok.apply_chat_template(req["messages"], tokenize=False, add_generation_prompt=True)
print("prompt tail:", repr(prompt[-80:]))
out, n, t0, last = [], 0, time.time(), None
for r in stream_generate(model, processor, prompt, max_tokens=req["max_tokens"], temperature=0.0):
    out.append(r.text); last = r
text = "".join(out)
json.dump({"text": text}, open(sys.argv[2], "w"), ensure_ascii=False)
print("prompt_tokens", last.prompt_tokens, "gen", last.generation_tokens, "gen tps %.1f" % last.generation_tps,
      "prompt tps %.1f" % last.prompt_tps, "peak %.2f GB" % last.peak_memory)
