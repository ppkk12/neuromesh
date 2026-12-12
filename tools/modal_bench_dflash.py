"""
DFlash2 drafting on a discrete GPU (Modal L4, Dawn/Vulkan) — tools/bench-dflash.ts on the real Nanbeige4.3-3B Q4_0 target
(ppkk12/neuromesh-nanbeige43-3b-q4_0) with the Nanbeige/Nanbeige4.3-3B-Dflash2 drafter converted to q8_0.

  $env:PYTHONUTF8=1; modal run tools/modal_bench_dflash.py

Cost safety: downloads and the drafter conversion run in a CPU container (prep); only the benchmark uses the L4 (bench), one call,
no retries, timeout BENCH_TIMEOUT s (L4 + 4 cores + 16 GiB ≈ $0.00031/s -> at most ~$0.19).
"""
import pathlib
import subprocess
import time

import modal

TARGET = "/vol/nanbeige4.3-3b-q4_0"
DRAFTER = "/vol/nanbeige43-3b-dflash2-q8_0"
HF_DRAFTER = "/vol/hf-nanbeige43-3b-dflash2"
OUT = "/vol/results-dflash/m6-dflash-l4.md"
BENCH_TIMEOUT = 600
HERE = pathlib.Path(__file__).resolve().parent.parent  # neuromesh/

vol = modal.Volume.from_name("neuromesh-m4a", create_if_missing=False)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-base-ubuntu22.04", add_python="3.12")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json"})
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

app = modal.App("neuromesh-m6-dflash", image=image)


@app.function(volumes={"/vol": vol}, cpu=4, memory=16384, timeout=1800, scaledown_window=2)
def prep() -> dict:
    """CPU only: fetch the target package and the drafter checkpoint, convert the drafter."""
    from huggingface_hub import snapshot_download

    vol.reload()
    t0 = time.time()
    if not pathlib.Path(TARGET, "manifest.json").exists():
        snapshot_download("ppkk12/neuromesh-nanbeige43-3b-q4_0", local_dir=TARGET)
    if not pathlib.Path(DRAFTER, "manifest.json").exists():
        snapshot_download("Nanbeige/Nanbeige4.3-3B-Dflash2", local_dir=HF_DRAFTER, allow_patterns=["*.json", "*.safetensors"])
        cmd = f"node --max-old-space-size=12288 --import tsx tools/convert-dflash.ts --hf {HF_DRAFTER} --out {DRAFTER} --dtype q8_0"
        print(f"$ {cmd}", flush=True)
        subprocess.run(cmd, shell=True, check=True, cwd="/app")
    vol.commit()
    return {"prepSeconds": round(time.time() - t0)}


@app.function(volumes={"/vol": vol}, gpu="L4", cpu=4, memory=16384, timeout=BENCH_TIMEOUT, scaledown_window=2)
def bench() -> dict:
    vol.reload()
    t0 = time.time()
    pathlib.Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    cmd = (f"node --max-old-space-size=8192 --import tsx tools/bench-dflash.ts --target {TARGET} --drafter {DRAFTER} --out {OUT}"
           " --machine 'NVIDIA L4 (Modal, WebGPU via Dawn/Vulkan)'")
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app")
    vol.commit()
    return {"md": pathlib.Path(OUT).read_text(encoding="utf-8"), "benchSeconds": round(time.time() - t0)}


@app.local_entrypoint()
def main():
    p = prep.remote()
    print(p)
    r = bench.remote()
    sec = r["benchSeconds"]
    usd = sec * (0.000222 + 4 * 0.0000131 + 16 * 0.00000222)
    md = r["md"] + f"\nModal: prep {p['prepSeconds']} s on CPU (4 cores), bench {sec} s on L4 + 4 cores + 16 GiB ≈ ${usd:.3f} (GPU part, list prices).\n"
    out = HERE / "results" / "m6-dflash-l4.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
