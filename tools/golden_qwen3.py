"""
Independent golden reference for Qwen3-0.6B using HF transformers (float32 compute on CPU).

Writes models/golden/qwen3-0.6b.json (token ids, greedy continuation, top-k logits) and
models/golden/qwen3-0.6b.<case>.logits.f32 (full last-position logits of the prompt, little-endian f32).
NeuroMesh tests compare their CPU / WebGPU / distributed logits against these files.

usage: python tools/golden_qwen3.py [--model <hf snapshot dir>] [--out models/golden] [--steps 24]
"""
import argparse
import json
import os
import pathlib
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_DIR = os.environ.get(
    "NEUROMESH_QWEN3_DIR",
    str(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"),
)

CASES = [
    ("ja", [{"role": "user", "content": "日本の四季について、短く説明してください。"}]),
    ("en", [{"role": "user", "content": "Explain what a transformer neural network is in two sentences."}]),
    ("code", [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_DIR)
    ap.add_argument("--out", default="models/golden")
    ap.add_argument("--steps", type=int, default=24)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    result = {"model": "Qwen3-0.6B", "dtype": "float32 (weights bf16 -> f32)", "transformers": __import__("transformers").__version__, "cases": []}
    for name, messages in CASES:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0, -1].float()
        logits.numpy().astype("<f4").tofile(out / f"qwen3-0.6b.{name}.logits.f32")
        top = torch.topk(logits, 20)
        # greedy continuation with KV cache (manual loop, no sampling)
        gen = []
        with torch.no_grad():
            o = model(torch.tensor([ids]), use_cache=True)
            past = o.past_key_values
            nxt = int(o.logits[0, -1].argmax())
            for _ in range(args.steps):
                gen.append(nxt)
                o = model(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
                past = o.past_key_values
                nxt = int(o.logits[0, -1].argmax())
        result["cases"].append(
            {
                "name": name,
                "text": text,
                "ids": ids,
                "top_ids": top.indices.tolist(),
                "top_logits": [float(v) for v in top.values],
                "greedy": gen,
                "greedy_text": tok.decode(gen),
            }
        )
        print(name, len(ids), "tokens; top1", int(top.indices[0]), repr(tok.decode(gen)))
    (out / "qwen3-0.6b.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
