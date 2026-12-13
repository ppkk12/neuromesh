"""
Real-model check of DeepSeek-V4.1-Flash-1017 Uncensored (GSQ-RCO IQ2_XXS) on Modal with mainline llama.cpp.

Cost control (every function has a hard timeout, so the worst case is bounded):
  1. download  - CPU only (4 cores, 16 GiB), <= 45 min  -> worst case ~ $0.25
  2. serve     - 1x H100 + 16 cores + 192 GiB, <= 15 min -> worst case ~ $1.65
The ~138.6 GB backbone does not fit one 80 GB H100: the routed experts of the last layers stay in CPU RAM
(`--n-cpu-moe`), everything else is offloaded. The 110.6 GB Engram table is shard 6 (mmap, read on demand).

usage:
  modal run tools/modal/deepseek_bench.py::download
  modal run tools/modal/deepseek_bench.py::serve        # prints a tunnel URL; NeuroMesh worker CLI connects to it
  modal volume delete neuromesh-ds41                     # afterwards (storage)
"""
import json
import os
import subprocess
import time
import urllib.request

import modal

REPO = "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-IQ2_XXS-GGUF"
PREFIX = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS"
ENGRAM = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
MODEL_DIR = "/models/ds41"

app = modal.App("neuromesh-ds41-bench")
vol = modal.Volume.from_name("neuromesh-ds41", create_if_missing=True, version=2)
state = modal.Dict.from_name("neuromesh-ds41-state", create_if_missing=True)

dl_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=1.0")
llama_image = modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12").entrypoint([])


@app.function(image=dl_image, cpu=4, memory=16384, timeout=45 * 60, volumes={"/models": vol})
def download():
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot_download(
        REPO,
        local_dir=MODEL_DIR,
        allow_patterns=[f"{PREFIX}-0000[1-5]-of-00006.gguf", ENGRAM, "chat_template.jinja"],
        max_workers=8,
    )
    # llama.cpp opens the Engram table as shard 6 of the split
    src, dst = f"{MODEL_DIR}/{ENGRAM}", f"{MODEL_DIR}/{PREFIX}-00006-of-00006.gguf"
    if os.path.exists(src) and not os.path.exists(dst):
        os.rename(src, dst)
    vol.commit()
    total = sum(os.path.getsize(os.path.join(MODEL_DIR, f)) for f in os.listdir(MODEL_DIR) if f.endswith(".gguf"))
    print(json.dumps({"seconds": round(time.time() - t0), "gb": round(total / 1e9, 2), "files": sorted(os.listdir(MODEL_DIR))}))


def _post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


PROMPTS = [
    "日本の四季について、それぞれの特徴を3文ずつ説明してください。",
    "Pythonでフィボナッチ数列をメモ化して計算する関数を書き、計算量も説明してください。",
]


@app.function(image=llama_image, gpu="H100", cpu=16, memory=192 * 1024, timeout=15 * 60, volumes={"/models": vol})
def serve(n_cpu_moe: int = 14, ctx: int = 8192, hold_seconds: int = 420):
    t0 = time.time()
    cmd = [
        "/app/llama-server", "-m", f"{MODEL_DIR}/{PREFIX}-00001-of-00006.gguf",
        "--jinja", "-ngl", "99", "--n-cpu-moe", str(n_cpu_moe), "-c", str(ctx), "--parallel", "1",
        "--host", "0.0.0.0", "--port", "8080", "--no-webui", "-fa", "on",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    import threading

    def pump():
        for line in proc.stdout:  # model-load messages only (no prompts are logged at default verbosity)
            tail.append(line.rstrip())
            del tail[:-60]

    threading.Thread(target=pump, daemon=True).start()
    while True:
        if proc.poll() is not None:
            print("\n".join(tail))
            raise RuntimeError("llama-server exited")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if time.time() - t0 > 10 * 60:
            print("\n".join(tail))
            raise RuntimeError("load timeout")
        time.sleep(3)
    load_s = round(time.time() - t0)
    print(f"loaded in {load_s}s")
    print("\n".join(l for l in tail if "offload" in l or "CUDA0 model buffer" in l or "CPU_Mapped" in l))

    results = []
    for p in PROMPTS:
        r = _post("http://127.0.0.1:8080/v1/chat/completions", {
            "messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0.6,
            "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
        })
        t = r.get("timings", {})
        results.append({
            "prompt": p, "text": r["choices"][0]["message"].get("content", ""),
            "prompt_tps": round(t.get("prompt_per_second", 0), 2), "gen_tps": round(t.get("predicted_per_second", 0), 2),
            "gen_tokens": t.get("predicted_n"),
        })
        print(json.dumps(results[-1], ensure_ascii=False))
    state["direct"] = {"load_s": load_s, "results": results}

    # expose llama-server to the NeuroMesh worker CLI (runs on the developer machine) for the end-to-end check
    with modal.forward(8080) as tunnel:
        state["tunnel"] = tunnel.url
        state["done"] = False
        print("tunnel", tunnel.url)
        end = time.time() + hold_seconds
        while time.time() < end and not state.get("done", False):
            time.sleep(2)
    state["tunnel"] = None
    proc.terminate()
    print(json.dumps({"total_s": round(time.time() - t0)}))
