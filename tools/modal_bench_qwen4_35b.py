"""
On Modal: convert huihui-ai/Huihui-Qwen4-35B-A3B-abliterated (qwen4_moe: 256-expert top-8 MoE, hyper-connections,
per-layer n-gram embedding) to a NeuroMesh Q4_0 package and benchmark it for real (single node vs origin + 3 compute
nodes with Split-Privacy, speculative decoding, failover).

  modal run tools/modal_bench_qwen4_35b.py                    # convert (once, cached in the Volume) -> single -> dist
  modal run tools/modal_bench_qwen4_35b.py --step convert     # only the CPU conversion job
  modal run tools/modal_bench_qwen4_35b.py --step single      # single-node bench (needs the package)
  modal run tools/modal_bench_qwen4_35b.py --step dist        # distributed bench (needs single.json)

The n-gram embedding table (160 M rows x 128, ~21 GB at Q8_0) is a separate package file (ngram.bin + per-page
SHA-256 in ngram.pages): it is never uploaded to a GPU; the origin reads the few rows each token needs from the
Volume with positional reads and verifies every page. Only the origin ever holds it (its row ids reveal tokens).

Cost rules (free tier): download + conversion run on a CPU-only container (no GPU billing); the 114 GB bf16 checkpoint
lives on the container's ephemeral disk and is discarded, only the package is kept in the Volume. GPU jobs use
timeout <= 1800 s and scaledown_window = 60 s, so no container stays warm after a run. The repository's
abliterated-patch-all/ directory is never downloaded.

GPU container: WebGPU through Dawn's Vulkan backend on the NVIDIA driver (see tools/modal_bench_27b.py).
"""
import json
import os
import pathlib
import subprocess
import time

import modal

REPO = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated"
REVISION = "ab982bc91941d8fb1404683ba9e8d3baef3ebe39"  # pinned: the revision inspected
PKG = "/vol/qwen4-35b-a3b-q4_0"
RESULTS = "/vol/results-qwen4"
GPU = "L4"  # 24 GB: ~19 GiB of Q4_0 weights (n-gram table stays on disk) + DeltaNet state + KV

HERE = pathlib.Path(__file__).resolve().parent.parent  # neuromesh/

vol = modal.Volume.from_name("neuromesh-m4b", create_if_missing=True)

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

app = modal.App("neuromesh-m4b", image=image)


def sh(cmd: str, **kw) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app", **kw)


@app.function(volumes={"/vol": vol}, cpu=8, memory=32768, timeout=7200)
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
                      allow_patterns=["model-*.safetensors", "model.safetensors.index.json", "config.json",
                                      "generation_config.json", "tokenizer.json", "tokenizer_config.json"],
                      ignore_patterns=["abliterated-patch-all/*"])
    dl = time.time() - t0
    print(f"downloaded in {dl:.0f} s", flush=True)
    # written straight into the Volume (the checkpoint already fills the ephemeral disk), then renamed when complete
    sh(f"rm -rf {PKG}.partial && node --max-old-space-size=8192 --import tsx tools/convert.ts --hf {hf} --out {PKG}.partial "
       f"--dtype q4_0 --ngram-dtype q8_0 --model-id qwen4-35b-a3b-abliterated-q4_0 && mv {PKG}.partial {PKG}")
    sh(f"rm -rf {hf}")
    vol.commit()
    m = json.load(open(f"{PKG}/manifest.json"))
    return {"cached": False, "downloadSeconds": round(dl), "totalSeconds": round(time.time() - t0), "totalBytes": m["totalBytes"],
            "ngramBytes": m.get("ngram", {}).get("bytes")}


@app.function(volumes={"/vol": vol}, gpu=GPU, cpu=8, memory=49152, timeout=1800, scaledown_window=60)
def bench(mode: str, steps: int = 64, codec: str = "default") -> dict:
    """GPU: tools/bench-27b.ts --mode single|dist on the converted package; results stay in the Volume."""
    vol.reload()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
    t0 = time.time()
    sh(f"node --max-old-space-size=8192 --import tsx tools/bench-27b.ts --mode {mode} --model {PKG} --out-dir {RESULTS} --steps {steps} --codec {codec}")
    vol.commit()
    name = f"dist-{codec}" if mode == "dist" and codec != "default" else mode
    out = json.load(open(f"{RESULTS}/{name}.json"))
    out["containerSeconds"] = round(time.time() - t0)
    return out


@app.function(volumes={"/vol": vol}, gpu=GPU, cpu=8, memory=49152, timeout=1800, scaledown_window=60)
def diag(prompt: str = "code") -> None:
    """GPU: tools/diag-codec.ts — which stage boundary / codec loses accuracy (one process, no network)."""
    vol.reload()
    sh(f"node --max-old-space-size=8192 --import tsx tools/diag-codec.ts --model {PKG} --ref {RESULTS}/single.json --prompt {prompt}")


@app.local_entrypoint()
def main(step: str = "all", steps: int = 64, codec: str = "default"):
    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    raw = res_dir / "m4-qwen4-35b-raw.json"
    state = json.loads(raw.read_text()) if raw.exists() else {}
    if step in ("all", "convert"):
        state["convert"] = convert.remote()
        print("convert:", state["convert"])
    if step == "diag":
        diag.remote(codec if codec in ("ja", "en", "code") else "code")
        return
    if step in ("all", "single"):
        state["single"] = bench.remote("single", steps)
    if step in ("all", "dist"):
        state["dist" if codec == "default" else f"dist-{codec}"] = bench.remote("dist", steps, codec)
    raw.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    print(f"raw results -> {raw}")
    if "single" in state:
        md = res_dir / "m4-qwen4-35b-bench.md"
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
    L.append(f"Package: {s.get('packageBytes', 0) / 2**30:.2f} GiB of shards (Q4_0 experts/attention, Q8_0 router + hyper-connection mixes + PLE"
             f" projections, incl. embed + LM head; vision tower, MTP head and QSA indexer skipped) + n-gram table"
             f" {(s.get('ngramBytes') or 0) / 2**30:.2f} GiB (Q8_0, read on demand from disk by the origin, never on a GPU).")
    L.append(f"n-gram table reads during the run: {s.get('ngramStats')}.")
    L.append("Context capped at 2048 tokens (QSA indexer budget: up to there the model's sparse attention selects every token, i.e. it is"
             " exactly dense attention).")
    L.append(f"(Greedy, chat template with thinking off, up to {s.get('steps')} new tokens, maxSeq {s.get('maxSeq')}.)"
    )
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
        cdc = d.get("codec", "q8o")
        L.append(f"Plan: {plan}. Hop codec {cdc} (the default for hyper-connection models: lossless; see the codec comparison below)."
                 f" RTT origin↔Node1 {d.get('rttMs')} ms.")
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
    cmp = [(k, state[k]) for k in ("dist-q8o", "dist-f16", "dist-f32") if k in state]
    if cmp:
        L.append("")
        L.append("## Hop codec comparison (same plan, same prompts; teacher-forced over the single-node tokens)")
        L.append("")
        L.append("| codec | wire B/token out / in | prompt | greedy tokens vs single | min / mean cos | argmax |")
        L.append("|---|---|---|---|---|---|")
        for k, job in cmp:
            for name, r in job.get("runs", {}).items():
                tf, w = r["teacherForced"], r["wireBytesPerToken"]
                L.append(f"| {k[5:]} | {w['outPerTok']} / {w['inPerTok']} | {name} | {r['vsSingle']['tokenMatch']} | {tf['minCos']} / {tf['meanCos']} | {tf['argmaxAgree']} |")
    if state.get("diag"):
        L.append("")
        L.append("### Where the loss comes from (tools/diag-codec.ts: one process, codec round trip at chosen boundaries)")
        L.append("")
        L.append("```text")
        L.extend(state["diag"])
        L.append("```")
        L.append("Residual values are small (max |x| < 100, nothing near the f16 range), yet f16 rounding at the first boundary alone"
                 " moves the worst logits row to cos 0.97: the 256-expert top-8 routing has near-ties that flip under any"
                 " perturbation, and a flip propagates through the remaining layers. Hence f32 hops by default for this family.")
    L.append("")
    L.append("## Modal usage (estimate from list prices)")
    tot = 0.0
    jobs = [("single", s), ("dist", d or {})] + [(k, state[k]) for k in ("dist-q8o", "dist-f16", "dist-f32") if k in state]
    for key, job in jobs:
        sec = job.get("containerSeconds")
        if sec:
            usd = sec * (PRICE["L4"] + 8 * PRICE["cpu_core"] + 48 * PRICE["mem_gib"])
            tot += usd
            L.append(f"- {key}: {sec} s on L4 + 8 cores + 48 GiB ≈ ${usd:.2f}")
    if c.get("totalSeconds"):
        usd = c["totalSeconds"] * (8 * PRICE["cpu_core"] + 32 * PRICE["mem_gib"])
        tot += usd
        L.append(f"- convert: {c['totalSeconds']} s on 8 cores + 32 GiB (no GPU) ≈ ${usd:.2f}")
    L.append(f"- total ≈ ${tot:.2f} (excludes image builds, container start-up and the Vulkan probes)")
    return "\n".join(L) + "\n"
