"""
Build tests/fixtures/nanbeige-tiny: a tiny random LOOPED checkpoint with the exact layout of
alfiwillianz/Nanbeige4.3-3B-Abliterated (model_type nanbeige, NanbeigeForCausalLM, rev 9bd929b):

  - 3 physical decoder layers run num_loops = 2 times (the real model: 22 x 2 = 44 logical layers), skip_loop_final_norm false:
    the final norm (model.norm) is applied after EVERY loop and the second loop starts from the normed state
  - Llama-style blocks: GQA (4 heads / 2 kv heads, head_dim 16 != hidden/heads), SwiGLU, RMSNorm, no QK-norm, no biases,
    whole-head neox RoPE with rope_theta 1.2e8, untied lm_head, bf16 weights

The model code is the REAL modeling_nanbeige.py (models/nanbeige43-3b-tokenizer/, loaded as a package so its relative import
works; nothing is re-implemented). golden.json holds the float32 logits of HF `NanbeigeForCausalLM.forward(use_cache=False)`
with eager attention for a fixed prompt and HF's greedy continuation, every step a FULL recompute (use_cache=False): the
DynamicCache path of the HF model indexes its cache by physical layer and is wrong for loops > 1, while a full recompute
(and the vLLM path with cache index loop*P+i) has the semantics the engine implements (one KV cache per LOGICAL layer).

Compatibility with transformers 5.x: the modeling file imports fine as is (checked with 5.23); the only shim is that the file
expects `config._attn_implementation` to be set to "eager" before the model is built.

Run (needs torch + transformers + safetensors):  PYTHONUTF8=1 python tools/make-nanbeige-fixture.py [path-to-modeling-dir]
"""
import base64
import importlib.util
import json
import os
import sys
import types

import torch
import transformers
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tests", "fixtures", "nanbeige-tiny")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "models", "nanbeige43-3b-tokenizer")
os.makedirs(OUT, exist_ok=True)

# load the real modeling / configuration files as a package (modeling does `from .configuration_nanbeige import ...`)
pkg = types.ModuleType("nanbeige_hf")
pkg.__path__ = [SRC]
sys.modules["nanbeige_hf"] = pkg
mods = {}
for name in ("configuration_nanbeige", "modeling_nanbeige"):
    spec = importlib.util.spec_from_file_location(f"nanbeige_hf.{name}", os.path.join(SRC, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[f"nanbeige_hf.{name}"] = m
    spec.loader.exec_module(m)
    mods[name] = m
NanbeigeConfig = mods["configuration_nanbeige"].NanbeigeConfig
NanbeigeForCausalLM = mods["modeling_nanbeige"].NanbeigeForCausalLM

torch.manual_seed(4321)
HF_CONFIG = dict(
    architectures=["NanbeigeForCausalLM"], attention_bias=False, attention_dropout=0.0, bos_token_id=500, eos_token_id=501,
    head_dim=16, hidden_act="silu", hidden_size=64, initializer_range=0.02, intermediate_size=128, kv_channels=16,
    loop_loss_weights=[], max_position_embeddings=4096, model_type="nanbeige", num_attention_heads=4,
    num_hidden_layers=3, num_key_value_heads=2, num_loops=2, pad_token_id=0, pretraining_tp=1, rms_norm_eps=1e-5,
    rope_scaling=None, rope_theta=120000000, skip_loop_final_norm=False, tie_word_embeddings=False,
    torch_dtype="bfloat16", use_cache=False, vocab_size=512,
)
cfg = NanbeigeConfig(**{k: v for k, v in HF_CONFIG.items() if k not in ("architectures", "model_type", "torch_dtype")})
cfg._attn_implementation = "eager"
model = NanbeigeForCausalLM(cfg).float().eval()

# random weights, rounded to bf16 like the real checkpoint (the golden is computed from exactly these values)
with torch.no_grad():
    for name, p in model.named_parameters():
        if "layernorm" in name:
            p.copy_(1.0 + 0.2 * torch.randn_like(p))
        elif name.endswith("model.norm.weight"):
            p.copy_(0.6 + 0.1 * torch.randn_like(p))
        elif "embed_tokens" in name:
            p.copy_(torch.randn_like(p))
        elif "lm_head" in name:
            p.copy_(torch.randn_like(p) * 0.5)
        elif "o_proj" in name or "down_proj" in name:
            p.copy_(torch.randn_like(p) * (0.7 / p.shape[-1] ** 0.5))
        else:
            p.copy_(torch.randn_like(p) * (1.0 / p.shape[-1] ** 0.5))
        p.copy_(p.to(torch.bfloat16).float())

tensors = {n: t.to(torch.bfloat16).contiguous() for n, t in model.state_dict().items()}
print("tensors:", sorted(tensors)[:6], "...", len(tensors), file=sys.stderr)
save_file(tensors, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(HF_CONFIG, f, indent=2)
with open(os.path.join(OUT, "generation_config.json"), "w") as f:
    json.dump({"bos_token_id": 500, "eos_token_id": 501, "pad_token_id": 0}, f, indent=2)

prompt = [5, 17, 300, 42, 9, 128, 77, 3, 211, 64, 400, 1]
STEPS = 12
with torch.no_grad():
    logits = model(torch.tensor([prompt]), use_cache=False).logits[0].float().contiguous()
    seq = list(prompt)
    greedy, last_rows = [], []
    for _ in range(STEPS):  # full recompute every step (use_cache=False)
        lg = model(torch.tensor([seq]), use_cache=False).logits[0, -1].float()
        t = int(lg.argmax())
        top2 = torch.topk(lg, 2).values
        last_rows.append(float(top2[0] - top2[1]))
        greedy.append(t)
        seq.append(t)
    # all logits of the full continued sequence (prompt + greedy): teacher-forced check of every position
    full = model(torch.tensor([seq[:-1]]), use_cache=False).logits[0].float().contiguous()
    # a single-pass sanity check: the same prompt through the model with the loops disabled must differ (loops matter)
    cfg1 = NanbeigeConfig(**{k: v for k, v in HF_CONFIG.items() if k not in ("architectures", "model_type", "torch_dtype")})
    cfg1.num_loops = 1
    cfg1._attn_implementation = "eager"
    m1 = NanbeigeForCausalLM(cfg1).float().eval()
    m1.load_state_dict(model.state_dict())
    one_loop = m1(torch.tensor([prompt]), use_cache=False).logits[0].float()
    loop_effect = float(1 - torch.nn.functional.cosine_similarity(one_loop.flatten(), logits.flatten(), dim=0))
b64 = lambda t: base64.b64encode(t.numpy().astype("<f4").tobytes()).decode()
golden = {
    "prompt": prompt,
    "vocab": 512,
    "logits_f32_b64": b64(logits),
    "greedy": greedy,
    "greedy_margins": last_rows,
    "full_logits_f32_b64": b64(full),
    "full_len": len(seq) - 1,
    "one_loop_cos_distance": loop_effect,
    "transformers": transformers.__version__,
    "torch": torch.__version__,
}
with open(os.path.join(OUT, "golden.json"), "w") as f:
    json.dump(golden, f, indent=1)
print("wrote", OUT, {k: v for k, v in golden.items() if not k.endswith("_b64")}, file=sys.stderr)
