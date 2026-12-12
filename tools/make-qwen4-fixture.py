"""
Build tests/fixtures/qwen4-tiny: a tiny random checkpoint with the exact LAYOUT of
huihui-ai/Huihui-Qwen4-35B-A3B-abliterated (model_type qwen4_moe, Qwen4MoeForConditionalGeneration):

  - nested config.json, names under model.language_model.*, untied lm_head, bf16 weights
  - 4 hyper-connection residual copies (GatedResidual before every block, hyper_connection_mixer head, no final norm)
  - per-layer n-gram embedding (PLE) at decoder layer 1 (ple_layer_ids [2]): hashed 2/3-gram ids, table split in
    ngram_embedding.shard_* parts, key/value projections, grouped norms, dilated causal conv
  - 3:1 Gated DeltaNet (sigmoid output gate) / attention with QSA indexer (budget >= the test context: dense)
  - fused MoE experts (gate_up_proj [E, 2I, H], down_proj [E, H, I]), shared expert with sigmoid gate
  - head_dim with partial_rotary_factor 0.25 and interleaved M-RoPE
  - vision (model.visual.*) and MTP (mtp.*) tensors that the converter must skip

golden.json: HF float32 logits of the whole prompt (which contains an eos, to exercise the n-gram segment reset)
and HF's greedy continuation with its KV / conv / n-gram caches.

Run (transformers >= 5.27 with qwen4_moe):  python tools/make-qwen4-fixture.py
"""
import base64
import json
import os
import sys

import torch
import transformers
from safetensors.torch import save_file
from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "qwen4-tiny")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(4321)

EOS = 500
layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
text = dict(
    attention_bias=False, attention_dropout=0.0, bos_token_id=EOS, eos_token_id=EOS, full_attention_interval=4,
    hc_count=4, hc_lowrank=32, head_dim=64, heads_per_ngram=2, hidden_act="silu", hidden_size=64,
    indexer_budget=64, indexer_compress_ratio=4, indexer_head_dim=16, indexer_kv_heads=1, indexer_n_heads=2,
    initializer_range=0.02, layer_types=layer_types, linear_conv_kernel_dim=4, linear_key_head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=32,
    make_ngram_vocab_size_divisible_by=64, mamba_ssm_dtype="float32", max_position_embeddings=1048576,
    moe_intermediate_size=32, mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False, ngram_size=3,
    ngram_vocab_size_base=50, num_attention_heads=2, num_experts=16, num_experts_per_tok=4, num_hidden_layers=4,
    num_key_value_heads=1, output_gate_type="sigmoid", partial_rotary_factor=0.25, ple_conv_kernel_size=4,
    ple_embed_dim=128, ple_layer_ids=[2], rms_norm_eps=1e-6,
    rope_parameters=dict(mrope_interleaved=True, mrope_section=[3, 3, 2], partial_rotary_factor=0.25,
                         rope_theta=10000000, rope_type="default"),
    shared_expert_intermediate_size=32, split_ngram_parts=2, tie_word_embeddings=False, use_cache=True,
    vocab_size=512,
)
cfg = Qwen4MoeTextConfig(**text)
model = Qwen4MoeForCausalLM(cfg).float().eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("A_log"):
            p.copy_(torch.log(torch.empty_like(p).uniform_(0.5, 8.0)))
        elif name.endswith("dt_bias"):
            p.copy_(torch.empty_like(p).uniform_(-1.0, 1.0))
        elif name.endswith("conv1d.weight"):
            p.copy_(torch.randn_like(p) * 0.4)
        elif "norm" in name:
            p.copy_(torch.randn_like(p) * 0.2)
        elif "ngram_embedding" in name or "embed_tokens" in name:
            p.copy_(torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) * (0.6 / p.shape[-1] ** 0.5))
        p.copy_(p.to(torch.bfloat16).float())

tensors = {}
parts = text["split_ngram_parts"]
for name, t in model.state_dict().items():
    hf = name if name == "lm_head.weight" else name.replace("model.", "model.language_model.", 1)
    if hf.endswith("ngram_embedding.weight"):
        rows = t.shape[0] // parts
        assert rows * parts == t.shape[0]
        for k in range(parts):
            tensors[hf.replace("ngram_embedding.weight", f"ngram_embedding.shard_{k}.weight")] = (
                t[k * rows:(k + 1) * rows].to(torch.bfloat16).contiguous())
        continue
    tensors[hf] = t.contiguous() if t.dtype == torch.long else t.to(torch.bfloat16).contiguous()
g = torch.Generator().manual_seed(7)
r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16)
tensors["model.visual.patch_embed.proj.weight"] = r(32, 3, 2, 4, 4)
tensors["model.visual.blocks.0.attn.qkv.weight"] = r(96, 32)
tensors["mtp.fc.weight"] = r(64, 128)
tensors["mtp.norm.weight"] = r(64)
save_file(tensors, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

config = {
    "architectures": ["Qwen4MoeForConditionalGeneration"], "image_token_id": 498, "language_model_only": False,
    "model_type": "qwen4_moe", "text_config": {**text, "model_type": "qwen4_moe_text"}, "tie_word_embeddings": False,
    "transformers_version": transformers.__version__, "video_token_id": 499, "vision_end_token_id": 497,
    "vision_start_token_id": 496,
}
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
with open(os.path.join(OUT, "generation_config.json"), "w") as f:
    json.dump({"bos_token_id": EOS, "eos_token_id": [502, EOS], "pad_token_id": EOS}, f, indent=2)

# an eos in the middle starts a new n-gram segment; repeated bigrams hit the same table rows
prompt = [5, 17, 300, 42, 9, 128, 77, EOS, 3, 211, 64, 400, 1, 42, 9, 17, 300]
with torch.no_grad():
    logits = model(torch.tensor([prompt])).logits[0].float().contiguous()
    out = model.generate(torch.tensor([prompt]), max_new_tokens=10, do_sample=False, eos_token_id=None, pad_token_id=0)
golden = {
    "prompt": prompt,
    "vocab": 512,
    "logits_f32_b64": base64.b64encode(logits.numpy().astype("<f4").tobytes()).decode(),
    "greedy": out[0, len(prompt):].tolist(),
    "transformers": transformers.__version__,
    "torch": torch.__version__,
}
with open(os.path.join(OUT, "golden.json"), "w") as f:
    json.dump(golden, f, indent=1)
print("wrote", OUT, {k: v for k, v in golden.items() if k != "logits_f32_b64"}, file=sys.stderr)
