"""
Mixed-precision activation hops for Qwen4-35B-A3B on Modal (L4): tools/diag-codec.ts --mixed on the package already in
the Volume neuromesh-m4b (no conversion). One function call, one run, no retries.

  $env:PYTHONUTF8=1; modal run tools/modal_diag_qwen4_hops.py

Cost cap: the GPU container is L4 + 4 cores + 32 GiB for at most TIMEOUT s (~$0.000222 + 4*0.0000131 + 32*0.00000222
per second); results/m6-qwen4-hops.md records the measured container seconds and the estimate.
"""
import json
import pathlib
import subprocess
import time

import modal

PKG = "/vol/qwen4-35b-a3b-q4_0"
RESULTS = "/vol/results-qwen4"
TIMEOUT = 720
HERE = pathlib.Path(__file__).resolve().parent.parent  # neuromesh/

vol = modal.Volume.from_name("neuromesh-m4b", create_if_missing=False)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-base-ubuntu22.04", add_python="3.12")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json"})
    .apt_install("curl", "ca-certificates", "libvulkan1", "libegl1", "libgl1", "libglvnd0", "libx11-6", "libxext6")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_24.x | bash -", "apt-get install -y nodejs")
    .add_local_file(HERE / "package.json", "/app/package.json", copy=True)
    .add_local_file(HERE / "package-lock.json", "/app/package-lock.json", copy=True)
    .run_commands("cd /app && npm ci --no-audit --no-fund")
    .add_local_file(HERE / "tsconfig.json", "/app/tsconfig.json")
    .add_local_dir(HERE / "src", "/app/src")
    .add_local_dir(HERE / "tools", "/app/tools", ignore=["*.py", "__pycache__"])
)

app = modal.App("neuromesh-m6-hops", image=image)


@app.function(volumes={"/vol": vol}, gpu="L4", cpu=4, memory=32768, timeout=TIMEOUT, scaledown_window=2)
def run() -> dict:
    vol.reload()
    t0 = time.time()
    out = f"{RESULTS}/hops.json"
    cmd = f"node --max-old-space-size=8192 --import tsx tools/diag-codec.ts --model {PKG} --mixed {out}"
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app")
    res = json.load(open(out))
    res["containerSeconds"] = round(time.time() - t0)
    return res


@app.local_entrypoint()
def main():
    res = run.remote()
    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / "m6-qwen4-hops.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    sec = res["containerSeconds"]
    usd = sec * (0.000222 + 4 * 0.0000131 + 32 * 0.00000222)
    L = ["# Mixed-precision activation hops, Qwen4-35B-A3B (L4)", "",
         "tools/diag-codec.ts --mixed: one process, whole model split at the 3-node plan's boundaries "
         f"{res['boundaries']} (origin [0,4) + 3 stages + origin tail [36,40)); at each boundary the residual stream goes through a real "
         "wire-codec encode/decode. Reference = the uncoded run in the same process. Teacher-forced over the 64 greedy tokens "
         "of each prompt (argmax agreement = tokens identical to single node; cos of the full logits rows).", "",
         "| scheme (boundary codecs for 4/15/25/36) | " + " | ".join(res["prompts"]) + " | min cos | mean-of-min cos | B/token (sum of 4 hops) | free run (identical prefix) |",
         "|---|" + "---|" * (len(res["prompts"]) + 4)]
    for r in res["schemes"]:
        cells = [f"{v['agree']}/{v['n']}" for v in r["per"].values()]
        mean_min = sum(v["minCos"] for v in r["per"].values()) / len(r["per"])
        fr = r.get("freeRunIdenticalPrefix")
        L.append(f"| {r['name']} ({'/'.join(r['codecs'])}) | " + " | ".join(cells) + f" | {r['minCos']:.5f} | {mean_min:.5f} | {r['bytesPerTok']} | {json.dumps(fr) if fr else '-'} |")
    L += ["", "Baseline teacher-forced argmax vs the free uncoded run: " + ", ".join(f"{k} {v['baselineTfAgree']}/{v['genTokens']}" for k, v in res["prompts"].items()), "",
          f"Modal: {sec} s container on L4 + 4 cores + 32 GiB ≈ ${usd:.3f} at list prices (L4 $0.000222/s)."]
    (res_dir / "m6-qwen4-hops.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
