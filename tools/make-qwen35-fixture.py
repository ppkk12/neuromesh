"""
Build tests/fixtures/qwen35-tiny: a tiny random checkpoint with the exact LAYOUT of
huihui-ai/Huihui-Qwen3.8-27B-abliterated (model_type qwen3_5, Qwen3_5ForConditionalGeneration):

  - nested config.json (text_config + vision_config), names under model.language_model.*
  - 3:1 Gated DeltaNet / full attention (full_attention_interval 4), nV = 3 nK, conv kernel 4
  - head_dim 256 with partial_rotary_factor 0.25 and interleaved M-RoPE sections [11, 11, 10]
  - output-gated attention (q_proj rows per head: [q_h | gate_h]), QK-norm, (1 + w) RMSNorm
  - vision tower (model.visual.*) and MTP head (mtp.*) tensors that the converter must skip
  - untied lm_head, bf16 weights (A_log / norms included), like the real checkpoint

golden.json holds HF transformers float32 logits for the whole prompt (computed from the bf16-rounded
weights) and HF's own greedy continuation (prefill = chunked DeltaNet kernel, decode = recurrent kernel),
so the NeuroMesh converter + CPU / WebGPU executors are checked against the reference implementation.
Text-only position ids are identical in the 3 M-RoPE sections, so M-RoPE equals plain RoPE over the
first head_dim * 0.25 dims.

Run (needs torch + transformers >= 5.8 with qwen3_5):  python tools/make-qwen35-fixture.py
"""
import base64
import json
import os
import sys

import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "qwen35-tiny")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1234)

layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
text = dict(
    attention_bias=False, attention_dropout=0.0, attn_output_gate=True, bos_token_id=500, eos_token_id=500,
    full_attention_interval=4, head_dim=256, hidden_act="silu", hidden_size=64, initializer_range=0.02,
    intermediate_size=128, layer_types=layer_types, linear_conv_kernel_dim=4, linear_key_head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=6, linear_value_head_dim=32, mamba_ssm_dtype="float32",
    max_position_embeddings=262144, model_type="qwen3_5_text", mtp_num_hidden_layers=1,
    mtp_use_dedicated_embeddings=False, num_attention_heads=2, num_hidden_layers=4, num_key_value_heads=1,
    output_gate_type="swish", partial_rotary_factor=0.25, rms_norm_eps=1e-6,
    rope_parameters=dict(mrope_interleaved=True, mrope_section=[11, 11, 10], partial_rotary_factor=0.25,
                         rope_theta=10000000, rope_type="default"),
    tie_word_embeddings=False, use_cache=True, vocab_size=512,
)
cfg = Qwen3_5TextConfig(**{k: v for k, v in text.items() if k != "model_type"})
model = Qwen3_5ForCausalLM(cfg).float().eval()

# Random weights everywhere (HF zero-inits the (1 + w) norms: randomize so the +1 shift is really tested),
# rounded to bf16 because the real checkpoint is bf16.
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
        else:
            p.copy_(torch.randn_like(p) * (0.6 / p.shape[-1] ** 0.5))
        p.copy_(p.to(torch.bfloat16).float())

tensors = {}
for name, t in model.state_dict().items():
    hf = name if name == "lm_head.weight" else name.replace("model.", "model.language_model.", 1)
    tensors[hf] = t.to(torch.bfloat16).contiguous()
# tensors of the multimodal checkpoint that a text-only conversion skips
g = torch.Generator().manual_seed(7)
r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16)
tensors["model.visual.patch_embed.proj.weight"] = r(32, 3, 2, 4, 4)
tensors["model.visual.patch_embed.proj.bias"] = r(32)
tensors["model.visual.blocks.0.attn.qkv.weight"] = r(96, 32)
tensors["model.visual.blocks.0.attn.qkv.bias"] = r(96)
tensors["model.visual.merger.linear_fc2.weight"] = r(64, 128)
tensors["mtp.fc.weight"] = r(64, 128)
tensors["mtp.layers.0.self_attn.q_proj.weight"] = r(1024, 64)
tensors["mtp.norm.weight"] = r(64)
save_file(tensors, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})

config = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "image_token_id": 498, "language_model_only": False, "model_type": "qwen3_5",
    "text_config": text, "tie_word_embeddings": False, "transformers_version": "5.8.0.dev0",
    "video_token_id": 499,
    "vision_config": {"deepstack_visual_indexes": [], "depth": 1, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 32,
                      "in_channels": 3, "intermediate_size": 64, "model_type": "qwen3_5", "num_heads": 2,
                      "num_position_embeddings": 64, "out_hidden_size": 64, "patch_size": 4, "spatial_merge_size": 2,
                      "temporal_patch_size": 2},
    "vision_end_token_id": 497, "vision_start_token_id": 496,
}
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
with open(os.path.join(OUT, "generation_config.json"), "w") as f:
    json.dump({"bos_token_id": 500, "eos_token_id": [501, 500], "pad_token_id": 500}, f, indent=2)

prompt = [5, 17, 300, 42, 9, 128, 77, 3, 211, 64, 400, 1]
with torch.no_grad():
    logits = model(torch.tensor([prompt])).logits[0].float().contiguous()
    out = model.generate(torch.tensor([prompt]), max_new_tokens=8, do_sample=False, eos_token_id=None, pad_token_id=0)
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
