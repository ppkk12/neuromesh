"""
Build tests/fixtures/dflash-tiny: a tiny random DFlash2 drafter (checkpoint layout of Nanbeige/Nanbeige4.3-3B-Dflash2: config.json +
model.safetensors, bf16) for the tiny looped Nanbeige target in tests/fixtures/nanbeige-tiny (3 physical layers x 2 loops = 6 logical layers).

The target side is the REAL modeling_nanbeige.py (models/nanbeige43-3b-tokenizer): forward hooks on its decoder layers record the
output of every LOGICAL layer (the layers run once per loop, so a hook fires 2 x 3 times) -> `features`. The HF repo of the drafter ships
no modeling code (only vLLM / SGLang implement it), so the drafter reference here is plain PyTorch written independently of the TS code
from the vLLM implementation (vllm/model_executor/models/qwen3_dflash2.py: non-CUDA fallbacks `_grouped_conv`, `_score_edges_reference`,
plus the Qwen3 attention / MLP and the DFlash context K/V projection). golden.json holds, for a fixed token sequence: the features of the
committed positions, the drafter block output (pre-norm stream), the unary logits of the draft rows, top-k candidates, the selector edge
scores and the greedy walk, plus the target's layer features themselves.

Run: PYTHONUTF8=1 python tools/make-dflash-fixture.py
"""
import base64, importlib.util, json, os, sys, types
import torch
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
TGT = os.path.join(HERE, "..", "tests", "fixtures", "nanbeige-tiny")
SRC = os.path.join(HERE, "..", "models", "nanbeige43-3b-tokenizer")
OUT = os.path.join(HERE, "..", "tests", "fixtures", "dflash-tiny")
os.makedirs(OUT, exist_ok=True)

pkg = types.ModuleType("nanbeige_hf"); pkg.__path__ = [SRC]; sys.modules["nanbeige_hf"] = pkg
mods = {}
for name in ("configuration_nanbeige", "modeling_nanbeige"):
    spec = importlib.util.spec_from_file_location(f"nanbeige_hf.{name}", os.path.join(SRC, name + ".py"))
    m = importlib.util.module_from_spec(spec); sys.modules[f"nanbeige_hf.{name}"] = m; spec.loader.exec_module(m); mods[name] = m
tcfg_json = json.load(open(os.path.join(TGT, "config.json")))
tcfg = mods["configuration_nanbeige"].NanbeigeConfig(**{k: v for k, v in tcfg_json.items() if k not in ("architectures", "model_type", "torch_dtype")})
tcfg._attn_implementation = "eager"
target = mods["modeling_nanbeige"].NanbeigeForCausalLM(tcfg).float().eval()
target.load_state_dict({k: v.float() for k, v in load_file(os.path.join(TGT, "model.safetensors")).items()})

torch.manual_seed(777)
H, NH, NKV, HD, I, L, B = 64, 4, 2, 16, 128, 2, 4          # block size 4 = 1 anchor + 3 drafts
V, NT = tcfg_json["vocab_size"], 6                          # 6 logical target layers
LAYER_IDS = [0, 3, 4]                                       # never a loop end (2, 5)
TAPS, GROUP, RANK, TOPK, MASK = 2, 16, 32, 4, 511
THETA, EPS = tcfg_json["rope_theta"], 1e-5
HFCFG = {
    "architectures": ["DFlash2DraftModel"], "attention_bias": False, "block_size": B, "draft_vocab_size": V,
    "dflash_config": {"attention_mode": "gqa", "conv_group_size": GROUP, "conv_kernel_size": TAPS, "mask_token_id": MASK,
                      "selector_rank": RANK, "selector_top_k": TOPK, "target_layer_ids": LAYER_IDS},
    "head_dim": HD, "hidden_size": H, "intermediate_size": I, "layer_types": ["full_attention"] * L, "model_type": "qwen3",
    "num_attention_heads": NH, "num_hidden_layers": L, "num_key_value_heads": NKV, "num_target_layers": NT,
    "rms_norm_eps": EPS, "rope_parameters": {"rope_theta": THETA, "rope_type": "default"}, "rope_theta": THETA,
    "tie_word_embeddings": False, "vocab_size": V,
}
def bf(t): return t.to(torch.bfloat16).float()
def rnd(*shape, s=None): return bf(torch.randn(*shape) * (s if s is not None else 1.0 / shape[-1] ** 0.5))
W = {}
W["fc.weight"] = rnd(H, NT_ := len(LAYER_IDS) * H)
W["hidden_norm.weight"] = bf(1 + 0.2 * torch.randn(H)); W["norm.weight"] = bf(0.8 + 0.2 * torch.randn(H))
W["candidate_selector.hidden_projection.weight"] = rnd(RANK, H)
W["candidate_selector.predecessor_codebook"] = rnd(V, RANK, s=0.5)
W["candidate_selector.successor_codebook"] = rnd(V, RANK, s=0.5)
for l in range(L):
    p = f"layers.{l}."
    W[p + "input_layernorm.weight"] = bf(1 + 0.2 * torch.randn(H)); W[p + "post_attention_layernorm.weight"] = bf(1 + 0.2 * torch.randn(H))
    W[p + "self_attn.q_proj.weight"] = rnd(NH * HD, H); W[p + "self_attn.k_proj.weight"] = rnd(NKV * HD, H)
    W[p + "self_attn.v_proj.weight"] = rnd(NKV * HD, H); W[p + "self_attn.o_proj.weight"] = rnd(H, NH * HD, s=0.7 / (NH * HD) ** 0.5)
    W[p + "self_attn.q_norm.weight"] = bf(1 + 0.2 * torch.randn(HD)); W[p + "self_attn.k_norm.weight"] = bf(1 + 0.2 * torch.randn(HD))
    W[p + "mlp.gate_proj.weight"] = rnd(I, H); W[p + "mlp.up_proj.weight"] = rnd(I, H); W[p + "mlp.down_proj.weight"] = rnd(H, I, s=0.7 / I ** 0.5)
    for c in ("attention_conv", "mlp_conv"):
        base = torch.zeros(2, TAPS, H); base[:, 0] = 1.0  # identity-ish tap 0
        W[p + c + ".base_kernel"] = bf(base + 0.3 * torch.randn(2, TAPS, H))
        W[p + c + ".kernel_projection.weight"] = rnd(2 * TAPS * (H // GROUP), H, s=0.3 / H ** 0.5)

def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
def rot_half(x): h = x.shape[-1] // 2; return torch.cat((-x[..., h:], x[..., :h]), -1)
def rope(x, pos):  # x [T, heads, HD] neox
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2).float() / HD))
    fr = pos.float()[:, None] * inv[None]; emb = torch.cat((fr, fr), -1)
    return x * emb.cos()[:, None] + rot_half(x) * emb.sin()[:, None]
def grouped_conv(x, delta, base):  # vLLM _grouped_conv torch fallback for ONE block: x [B, H], delta [B, TAPS, G], base [TAPS, H]
    blocks = x.unflatten(-1, (H // GROUP, GROUP))
    coef = base.view(1, TAPS, H // GROUP, GROUP) + delta.unsqueeze(-1)
    out = coef[:, 0] * blocks
    position = torch.arange(x.shape[0])
    for tap in range(1, TAPS):
        shifted = torch.nn.functional.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        out = out + coef[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return out.flatten(-2)
def conv_prepare(x, p):
    co = (x @ W[p + ".kernel_projection.weight"].T).reshape(x.shape[0], 2, TAPS, H // GROUP)
    return grouped_conv(x, co[:, 0], W[p + ".base_kernel"][0]), co[:, 1]
def conv_finish(x, co, p): return grouped_conv(x, co, W[p + ".base_kernel"][1])

def drafter(feats, anchor, p0):
    """feats [p0, NT*H] of positions 0..p0-1; anchor token at position p0; returns pre-norm stream [B, H]"""
    ctx = rms(feats @ W["fc.weight"].T, W["hidden_norm.weight"])
    emb = target.model.embed_tokens.weight
    x = torch.stack([emb[anchor]] + [emb[MASK]] * (B - 1))
    pos_c = torch.arange(p0); pos_b = torch.arange(p0, p0 + B)
    for l in range(L):
        p = f"layers.{l}."
        h = rms(x, W[p + "input_layernorm.weight"])
        h, co = conv_prepare(h, p + "attention_conv")
        q = (h @ W[p + "self_attn.q_proj.weight"].T).view(B, NH, HD); k = (h @ W[p + "self_attn.k_proj.weight"].T).view(B, NKV, HD)
        v = (h @ W[p + "self_attn.v_proj.weight"].T).view(B, NKV, HD)
        kc = (ctx @ W[p + "self_attn.k_proj.weight"].T).view(p0, NKV, HD); vc = (ctx @ W[p + "self_attn.v_proj.weight"].T).view(p0, NKV, HD)
        q = rope(rms(q, W[p + "self_attn.q_norm.weight"]), pos_b)
        k = rope(rms(k, W[p + "self_attn.k_norm.weight"]), pos_b); kc = rope(rms(kc, W[p + "self_attn.k_norm.weight"]), pos_c)
        K = torch.cat([kc, k]); Vv = torch.cat([vc, v])
        K = K.repeat_interleave(NH // NKV, dim=1); Vv = Vv.repeat_interleave(NH // NKV, dim=1)
        att = torch.einsum("bhd,jhd->bhj", q, K) / HD ** 0.5
        a = torch.einsum("bhj,jhd->bhd", att.softmax(-1), Vv).reshape(B, NH * HD)
        a = a @ W[p + "self_attn.o_proj.weight"].T
        x = x + conv_finish(a, co, p + "attention_conv")
        h = rms(x, W[p + "post_attention_layernorm.weight"])
        h, co = conv_prepare(h, p + "mlp_conv")
        m = (torch.nn.functional.silu(h @ W[p + "mlp.gate_proj.weight"].T) * (h @ W[p + "mlp.up_proj.weight"].T)) @ W[p + "mlp.down_proj.weight"].T
        x = x + conv_finish(m, co, p + "mlp_conv")
    return x

# ---- target features via hooks on the real modeling code
seq = [5, 17, 300, 42, 9, 128, 77, 3, 211, 64, 400, 1, 250, 33]   # 13 committed positions + anchor = seq[-1]
p0 = len(seq) - 1
outs = []
hooks = [layer.register_forward_hook(lambda m, i, o: outs.append((o[0] if isinstance(o, tuple) else o).detach().float())) for layer in target.model.layers]
with torch.no_grad():
    target(torch.tensor([seq]), use_cache=False)
for h in hooks: h.remove()
assert len(outs) == NT, len(outs)
layer_out = torch.stack([o[0] for o in outs])               # [NT, len(seq), H]
feats = torch.cat([layer_out[i][:p0] for i in LAYER_IDS], -1)  # [p0, 3H]
with torch.no_grad():
    x = drafter(feats, seq[-1], p0)
    out = rms(x, W["norm.weight"])
    lm = target.lm_head.weight
    logits = out[1:] @ lm.T                                   # [B-1, V]
    vals, ids = logits.topk(TOPK, dim=-1)
    hid = out[1:] @ W["candidate_selector.hidden_projection.weight"].T
    pred, succ = W["candidate_selector.predecessor_codebook"], W["candidate_selector.successor_codebook"]
    anchor_t = torch.tensor([seq[-1]])
    pids = torch.cat((anchor_t[:, None].expand(-1, TOPK)[None], ids[:-1][None]), dim=1)[0] if False else None
    prev = torch.cat((anchor_t[None, :].expand(1, TOPK), ids[:-1]), 0)   # [B-1, TOPK] predecessors per step
    scores = vals[:, None, :] + torch.einsum("lpr,lcr->lpc", pred[prev] * hid[:, None, :], succ[ids])  # [B-1, TOPK(prev), TOPK(cand)]
    walk, prev_i = [], 0
    for l in range(B - 1):
        c = int(scores[l, prev_i].argmax()); walk.append(int(ids[l, c])); prev_i = c
b64 = lambda t: base64.b64encode(t.contiguous().float().numpy().astype("<f4").tobytes()).decode()
save_file({k: v.to(torch.bfloat16).contiguous() for k, v in W.items()}, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
json.dump(HFCFG, open(os.path.join(OUT, "config.json"), "w"), indent=1)
golden = {"seq": seq, "p0": p0, "block": B, "layer_ids": LAYER_IDS, "hidden": H, "vocab": V, "topk": TOPK,
          "layer_out_f32_b64": b64(layer_out), "feats_f32_b64": b64(feats), "x_f32_b64": b64(x), "logits_f32_b64": b64(logits),
          "cand_ids": ids.tolist(), "scores_f32_b64": b64(scores), "walk": walk, "transformers": __import__("transformers").__version__, "torch": torch.__version__}
json.dump(golden, open(os.path.join(OUT, "golden.json"), "w"))
print("wrote", OUT, "walk", walk, "sizes", {f: os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)}, file=sys.stderr)
