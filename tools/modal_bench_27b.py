"""
On Modal: convert huihui-ai/Huihui-Qwen3.8-27B-abliterated to a NeuroMesh Q4_0 package and benchmark it
for real (single node vs origin + 3 compute nodes, speculative decoding, failover).

  modal run tools/modal_bench_27b.py                       # convert (once, cached in the Volume) -> single -> dist
  modal run tools/modal_bench_27b.py --step convert        # only the CPU conversion job
  modal run tools/modal_bench_27b.py --step single         # single-node bench (needs the package)
  modal run tools/modal_bench_27b.py --step dist           # distributed bench (needs single.json from the single step)
  (publishing the package: tools/modal_publish_27b.py, separate app, never run automatically)

Cost rules (free tier): download + conversion run on a CPU-only container (no GPU billing); the raw 55 GB
checkpoint lives on the container's ephemeral disk and is discarded, only the ~15 GB package is kept in the
Volume. GPU jobs use timeout <= 1800 s and scaledown_window = 60 s, so no container stays warm after a run.

The GPU container runs WebGPU through Dawn's Vulkan backend on the NVIDIA driver Modal mounts
(/etc/vulkan/icd.d/nvidia_icd.json + libGLX_nvidia); it needs the glvnd loader libraries (libegl1/libgl1/
libglvnd0), otherwise vkCreateInstance fails with VK_ERROR_INCOMPATIBLE_DRIVER and Dawn falls back to llvmpipe.
"""
import json
import os
import pathlib
import subprocess
import time

import modal

REPO = "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
REVISION = "739e3c5b89849f6c238ce1e5b70008612ae42cdd"  # pinned: the revision inspected
PKG = "/vol/qwen3.8-27b-q4_0"
RESULTS = "/vol/results"
GPU = "L4"  # Vulkan verified on L4 (24 GB); the package (15 GB) + DeltaNet state + KV fit on one card

HERE = pathlib.Path(__file__).resolve().parent.parent  # neuromesh/

vol = modal.Volume.from_name("neuromesh-m4a", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-base-ubuntu22.04", add_python="3.12")
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all",  # graphics capability = the Vulkan ICD is mounted
        "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",  # NVIDIA only (no llvmpipe fallback)
    })
    .apt_install("curl", "ca-certificates", "libvulkan1", "libegl1", "libgl1", "libglvnd0", "libx11-6", "libxext6")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_24.x | bash -", "apt-get install -y nodejs")
    .pip_install("huggingface_hub==2.4.0")
    .add_local_file(HERE / "package.json", "/app/package.json", copy=True)
    .add_local_file(HERE / "package-lock.json", "/app/package-lock.json", copy=True)
    .run_commands("cd /app && npm ci --no-audit --no-fund")
    .add_local_file(HERE / "tsconfig.json", "/app/tsconfig.json")
    .add_local_dir(HERE / "src", "/app/src")
    .add_local_dir(HERE / "tools", "/app/tools", ignore=["*.py", "__pycache__"])
)

app = modal.App("neuromesh-m4a", image=image)


def sh(cmd: str, **kw) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app", **kw)


@app.function(volumes={"/vol": vol}, cpu=8, memory=16384, timeout=3600)
def convert() -> dict:
    """CPU only: download the safetensors checkpoint (ephemeral disk) -> Q4_0 package in the Volume."""
    if os.path.exists(f"{PKG}/manifest.json"):
        m = json.load(open(f"{PKG}/manifest.json"))
        print(f"package already in the Volume: {m['modelId']} {m['totalBytes'] / 2**30:.2f} GiB", flush=True)
        return {"cached": True, "totalBytes": m["totalBytes"]}
    from huggingface_hub import snapshot_download

    t0 = time.time()
    hf = "/tmp/hf"
    snapshot_download(REPO, revision=REVISION, local_dir=hf,
                      allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json",
                                      "generation_config.json", "tokenizer.json", "tokenizer_config.json"])
    dl = time.time() - t0
    print(f"downloaded in {dl:.0f} s", flush=True)
    tmp_out = "/tmp/pkg"
    sh(f"node --max-old-space-size=8192 --import tsx tools/convert.ts --hf {hf} --out {tmp_out} --dtype q4_0 "
       f"--model-id qwen3.8-27b-abliterated-q4_0")
    sh(f"rm -rf {PKG}.partial && cp -r {tmp_out} {PKG}.partial && mv {PKG}.partial {PKG}")
    vol.commit()
    m = json.load(open(f"{PKG}/manifest.json"))
    return {"cached": False, "downloadSeconds": round(dl), "totalSeconds": round(time.time() - t0), "totalBytes": m["totalBytes"]}


@app.function(volumes={"/vol": vol}, gpu=GPU, cpu=8, memory=49152, timeout=1800, scaledown_window=60)
def bench(mode: str, steps: int = 64) -> dict:
    """GPU: tools/bench-27b.ts --mode single|dist on the converted package; results stay in the Volume."""
    vol.reload()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    t0 = time.time()
    sh(f"node --max-old-space-size=8192 --import tsx tools/bench-27b.ts --mode {mode} --model {PKG} --out-dir {RESULTS} --steps {steps}")
    vol.commit()
    out = json.load(open(f"{RESULTS}/{mode}.json"))
    out["containerSeconds"] = round(time.time() - t0)
    return out


@app.local_entrypoint()
def main(step: str = "all", steps: int = 64):
    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    raw = res_dir / "m4-qwen38-27b-raw.json"
    state = json.loads(raw.read_text()) if raw.exists() else {}
    if step in ("all", "convert"):
        state["convert"] = convert.remote()
        print("convert:", state["convert"])
    if step in ("all", "single"):
        state["single"] = bench.remote("single", steps)
    if step in ("all", "dist"):
        state["dist"] = bench.remote("dist", steps)
    raw.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    print(f"raw results -> {raw}")
    if "single" in state:
        md = res_dir / "m4-qwen38-27b-bench.md"
        md.write_text(render_md(state), encoding="utf-8")
        print(f"report -> {md}")


# Modal list prices used for the credit estimate (USD, per second): L4 GPU, CPU core, GiB of memory
PRICE = {"L4": 0.000222, "cpu_core": 0.0000131, "mem_gib": 0.00000222}


def render_md(state: dict) -> str:
    s, d, c = state.get("single", {}), state.get("dist"), state.get("convert", {})
    L = []
    L.append(f"# {REPO} (Q4_0) on NeuroMesh — measured")
    L.append("")
    L.append(f"Revision `{REVISION}`. GPU: {s.get('gpu')}. WebGPU = Dawn (Vulkan) on the NVIDIA driver; every node is a separate"
             " process with its own WebGPU device on the same GPU; links are real WebSockets on localhost.")
    L.append(f"Package: {s.get('packageBytes', 0) / 2**30:.2f} GiB (Q4_0 weights incl. embed + LM head; vision tower and MTP head skipped)."
             f" Greedy, chat template with thinking off, up to {s.get('steps')} new tokens, maxSeq {s.get('maxSeq')}.")
    if c and not c.get("cached"):
        L.append(f"Conversion (CPU container, no GPU): download {c.get('downloadSeconds')} s, total {c.get('totalSeconds')} s.")
    L.append("")
    L.append("## Single node (whole model, one process)")
    m = s.get("memory", {})
    L.append(f"Memory: weights {m.get('weightMiB')} MiB + DeltaNet state/KV {m.get('stateMiB')} MiB; process RSS {m.get('rssMiB')} MiB;"
             f" GPU used {m.get('gpu', {}).get('usedMiB')} MiB.")
    L.append("")
    L.append("| prompt | prompt tok | gen tok | prefill ms | plain tok/s | adaptive tok/s | adaptive steps | adaptive == plain | teacher-forced argmax |")
    L.append("|---|---:|---:|---:|---:|---:|---|---|---|")
    for name, r in s.get("runs", {}).items():
        p, a = r["plain"], r["adaptive"]
        sp = a.get("spec") or {}
        L.append(f"| {name} | {s['promptTokens'][name]} | {len(p['tokens'])} | {p['prefillMs']} | {p['decodeTokPerSec']:.2f} |"
                 f" {a['decodeTokPerSec']:.2f} ({a['decodeTokPerSec'] / p['decodeTokPerSec']:.2f}x) |"
                 f" {sp.get('verifySteps', 0)} verify + {sp.get('plainSteps', 0)} plain, {sp.get('acceptRate', 0) * 100:.0f}% accepted |"
                 f" {'identical' if p['tokens'] == a['tokens'] else 'DIFFERS'} | {r.get('teacherForcedArgmaxAgree')} |")
    L.append("")
    L.append("### Generated text (single node, greedy)")
    for name, r in s.get("runs", {}).items():
        L.append(f"**{name}**")
        L.append("")
        L.append("```text")
        L.append(r["plain"]["text"].strip())
        L.append("```")
    if d:
        L.append("")
        L.append("## Distributed: origin + 3 compute nodes (Split-Privacy)")
        plan = " → ".join(f"{x['node']}[{x['start']},{x['end']})" for x in d.get("plan", []))
        L.append(f"Plan: {plan}. Activations q8o (int8 blocks + outliers), return hop f16. RTT origin↔Node1 {d.get('rttMs')} ms.")
        L.append("")
        L.append("| process | layers | weights MiB | state MiB | RSS MiB | GPU MiB |")
        L.append("|---|---|---:|---:|---:|---:|")
        for p in d.get("memory", {}).get("processes", []):
            L.append(f"| {p['name']} | {p['range']} | {p['weightMiB']} | {p['stateMiB']} | {p['rssMiB']} | {p['gpuMiB'] if p['gpuMiB'] is not None else 'n/a'} |")
        L.append(f"GPU memory used (all 4 processes): {d.get('memory', {}).get('gpuUsedMiB')} MiB.")
        L.append("")
        L.append("| prompt | plain tok/s | adaptive tok/s | tokens vs single node | teacher-forced logits vs single (min / mean cos, argmax) | wire B/token out / in | adaptive == plain |")
        L.append("|---|---:|---:|---|---|---|---|")
        for name, r in d.get("runs", {}).items():
            p, a, tf, v, w = r["plain"], r["adaptive"], r["teacherForced"], r["vsSingle"], r["wireBytesPerToken"]
            L.append(f"| {name} | {p['decodeTokPerSec']:.2f} | {a['decodeTokPerSec']:.2f} ({a['decodeTokPerSec'] / p['decodeTokPerSec']:.2f}x) |"
                     f" {v['tokenMatch']} | {tf['minCos']} / {tf['meanCos']}, {tf['argmaxAgree']} | {w['outPerTok']} / {w['inPerTok']} |"
                     f" {'identical' if v['adaptiveIdenticalToPlain'] else 'DIFFERS'} |")
        f = d.get("failover", {})
        L.append("")
        L.append("### Self-healing")
        rec = (f.get("recoveries") or [{}])[0]
        L.append(f"{f.get('killedNode')} SIGKILLed after step {f.get('killedAfterStep')}: healed at step {rec.get('step')} in"
                 f" {rec.get('ms', 0):.0f} ms (re-plan + re-assign + replay of {rec.get('replayed')} tokens); layout after:"
                 f" {', '.join(f.get('layoutAfter', []))}. Tokens identical to the distributed run without failure:"
                 f" {f.get('tokensIdenticalToDistBeforeKill')}; vs single node: {f.get('tokenMatchVsSingle')}.")
    L.append("")
    L.append("## Modal usage (estimate from list prices)")
    tot = 0.0
    for key, job in (("single", s), ("dist", d or {})):
        sec = job.get("containerSeconds")
        if sec:
            usd = sec * (PRICE["L4"] + 8 * PRICE["cpu_core"] + 48 * PRICE["mem_gib"])
            tot += usd
            L.append(f"- {key}: {sec} s on L4 + 8 cores + 48 GiB ≈ ${usd:.2f}")
    if c.get("totalSeconds"):
        usd = c["totalSeconds"] * (8 * PRICE["cpu_core"] + 16 * PRICE["mem_gib"])
        tot += usd
        L.append(f"- convert: {c['totalSeconds']} s on 8 cores + 16 GiB (no GPU) ≈ ${usd:.2f}")
    L.append(f"- total ≈ ${tot:.2f} (excludes image builds, container start-up and the Vulkan probes)")
    return "\n".join(L) + "\n"
