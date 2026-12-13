"""
End-to-end check of the real model through NeuroMesh, run on the developer machine while `deepseek_bench.py::serve`
holds llama-server open behind a Modal tunnel:

  llama-server (Modal H200) <- worker CLI `start --llama-url <tunnel>` <-WSS-> PoolDO (local workerd)
                                                       <-WSS-> worker CLI `serve` (OpenAI API) <- this script

usage: python tools/modal/bridge_check.py http://127.0.0.1:8790 dist/cli/neuromesh-worker.mjs
Prints only measurements and the model's answers to the fixed test prompts below.
"""
import json
import secrets
import subprocess
import sys
import threading
import time
import urllib.request

import modal

BASE, CLI = sys.argv[1], sys.argv[2]
PORT = 11499
PROMPTS = [
    "あなたは何者ですか？日本語で3文で自己紹介してください。",
    "猫が主人公の短い物語を200字程度で書いてください。",
]
state = modal.Dict.from_name("neuromesh-ds41-state", create_if_missing=True)


def spawn(args):
    p = subprocess.Popen(["node", CLI, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    out = []
    threading.Thread(target=lambda: [out.append(l) for l in p.stdout], daemon=True).start()
    return p, out


def until(f, what, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = f()
        if v:
            return v
        time.sleep(1)
    raise TimeoutError(what)


tunnel = until(lambda: state.get("tunnel"), "tunnel", 10 * 60)
print("tunnel up; direct llama-server bench:", json.dumps(state.get("direct"), ensure_ascii=False), flush=True)
procs = []
try:
    w, wout = spawn(["start", "--server", BASE, "--token", secrets.token_urlsafe(32), "--llama-url", tunnel, "--vram", "141", "--ram", "128"])
    procs.append(w)
    until(lambda: any("registered as" in l for l in wout), "worker registered", 60)
    print("worker:", [l.strip() for l in wout if "registered" in l][0], flush=True)
    s, sout = spawn(["serve", "--server", BASE, "--token", secrets.token_urlsafe(32), "--port", str(PORT)])
    procs.append(s)
    until(lambda: any("OpenAI-compatible" in l for l in sout), "serve", 30)
    for prompt in PROMPTS:
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 200, "temperature": 0.7, "stream": True,
                "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
        t0 = time.time()
        first = None
        text = ""
        usage = None
        with urllib.request.urlopen(req, timeout=240) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: {"):
                    continue
                ev = json.loads(line[6:])
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    c = ch.get("delta", {}).get("content")
                    if c:
                        if first is None:
                            first = time.time()
                        text += c
        t1 = time.time()
        n = (usage or {}).get("completion_tokens") or 0
        print(json.dumps({
            "prompt": prompt, "ttft_s": round((first or t1) - t0, 2), "total_s": round(t1 - t0, 2), "completion_tokens": n,
            "e2e_tok_s": round(n / max(0.001, t1 - (first or t0)), 2), "text": text,
        }, ensure_ascii=False), flush=True)
    print("worker log:", [l.strip() for l in wout if "job done" in l], flush=True)
finally:
    state["done"] = True
    for p in procs:
        p.kill()
