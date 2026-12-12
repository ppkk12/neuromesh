"""
Publish converted NeuroMesh packages from the Modal Volumes to public Hugging Face model repos of the account that
owns the Modal secret `hf-token`, and convert the small 2-device model first. CPU containers only (no GPU billing).

  modal run tools/modal_publish_hf.py --step convert-small     # Huihui-Qwen3.5-4B-abliterated -> Q4_0 (CPU)
  modal run tools/modal_publish_hf.py --step convert-nanbeige  # Nanbeige4.3-3B-Abliterated (looped 22 x 2) -> Q4_0 (CPU)
  modal run tools/modal_publish_hf.py --step publish --model small|qwen38|qwen4|nanbeige
  modal run tools/modal_publish_hf.py --step all               # convert-small, then publish all three

The browser reads the packages straight from https://huggingface.co/<user>/<repo>/resolve/main/ (manifest.json,
shards, tokenizer, and for Qwen4 the n-gram table via 16 KiB Range requests). Every shard and every n-gram page is
SHA-256-checked against the manifest, so the hosting is untrusted by design.

The token is read from the secret's environment and never printed. Licenses: the sources are Apache-2.0
derivatives of Qwen models (huihui-ai abliterated) and of Nanbeige4.3-3B (alfiwillianz abliterated); the model card
keeps the attribution.
"""
import json
import os
import pathlib
import subprocess
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent.parent  # neuromesh/

vol_a = modal.Volume.from_name("neuromesh-m4a", create_if_missing=False)
vol_b = modal.Volume.from_name("neuromesh-m4b", create_if_missing=False)

MODELS = {
    "small": {
        "vol": "b", "pkg": "/vb/qwen3.5-4b-q4_0", "repo": "neuromesh-qwen35-4b-q4_0",
        "src": "huihui-ai/Huihui-Qwen3.5-4B-abliterated", "rev": "5581467dfd52bf338c782006a6cdce05c42594be",
        "title": "Qwen3.5-4B abliterated", "note": "2 devices (8 GB PC + phone): ~2.5 GB of Q4_0 shards.",
        "credit": "the Qwen team and to huihui-ai for the abliteration",
    },
    "nanbeige": {
        "vol": "b", "pkg": "/vb/nanbeige4.3-3b-q4_0", "repo": "neuromesh-nanbeige43-3b-q4_0", "model_id": "nanbeige4.3-3b-abliterated-q4_0",
        "src": "alfiwillianz/Nanbeige4.3-3B-Abliterated", "rev": "9bd929b39cb34d1a4f378387bad1b23039c56b2e",
        "title": "Nanbeige4.3-3B Abliterated",
        "note": "Looped Transformer: 22 physical layers run twice (44 logical layers, own KV cache per loop); the weights of a "
                "physical layer are shipped once and shared by both loops. ~2.4 GB of Q4_0 shards: one 8 GB PC.",
        "credit": "the Nanbeige team (BOSS Zhipin) and to alfiwillianz for the loop-aware abliteration",
    },
    "qwen38": {
        "vol": "a", "pkg": "/va/qwen3.8-27b-q4_0", "repo": "neuromesh-qwen38-27b-q4_0",
        "src": "huihui-ai/Huihui-Qwen3.8-27B-abliterated", "rev": "739e3c5b89849f6c238ce1e5b70008612ae42cdd",
        "title": "Qwen3.8-27B abliterated", "note": "~15 GB of Q4_0 shards: 3+ devices or one 24 GB GPU.",
        "credit": "the Qwen team and to huihui-ai for the abliteration",
    },
    "qwen4": {
        "vol": "b", "pkg": "/vb/qwen4-35b-a3b-q4_0", "repo": "neuromesh-qwen4-35b-a3b-q4_0",
        "src": "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated", "rev": "ab982bc91941d8fb1404683ba9e8d3baef3ebe39",
        "title": "Qwen4-35B-A3B abliterated",
        "note": "~19 GB of Q4_0 shards + a 20 GB n-gram table that only the asking device reads, row by row (never loaded whole).",
        "credit": "the Qwen team and to huihui-ai for the abliteration",
    },
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates")
    .run_commands("curl -fsSL https://deb.nodesource.com/setup_24.x | bash -", "apt-get install -y nodejs")
    .pip_install("huggingface_hub==2.4.0")
    .add_local_file(HERE / "package.json", "/app/package.json", copy=True)
    .add_local_file(HERE / "package-lock.json", "/app/package-lock.json", copy=True)
    .run_commands("cd /app && npm ci --no-audit --no-fund")
    .add_local_file(HERE / "tsconfig.json", "/app/tsconfig.json")
    .add_local_dir(HERE / "src", "/app/src")
    .add_local_dir(HERE / "tools", "/app/tools", ignore=["*.py", "__pycache__"])
)
app = modal.App("neuromesh-publish", image=image)
VOLS = {"/va": vol_a, "/vb": vol_b}


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/app")


def hf_token() -> str:
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    cands = [v for v in os.environ.values() if v.startswith("hf_")]
    if len(cands) == 1:
        return cands[0]
    raise RuntimeError("secret hf-token: no HF token variable found (expected HF_TOKEN)")


@app.function(volumes=VOLS, cpu=8, memory=16384, timeout=3600)
def convert_hf(key: str) -> dict:
    """HF safetensors -> NeuroMesh Q4_0 package on the Volume (CPU only)."""
    m = MODELS[key]
    vol_b.reload()
    if os.path.exists(f"{m['pkg']}/manifest.json"):
        return {"cached": True}
    from huggingface_hub import snapshot_download

    t0 = time.time()
    hf = f"/tmp/hf-{key}"
    snapshot_download(m["src"], revision=m["rev"], local_dir=hf,
                      allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                                      "tokenizer.json", "tokenizer_config.json"])
    dl = round(time.time() - t0)
    sh(f"rm -rf {m['pkg']}.partial && node --max-old-space-size=8192 --import tsx tools/convert.ts --hf {hf} --out {m['pkg']}.partial "
       f"--dtype q4_0 --model-id {m.get('model_id', 'qwen3.5-4b-abliterated-q4_0')} && mv {m['pkg']}.partial {m['pkg']}")
    vol_b.commit()
    man = json.load(open(f"{m['pkg']}/manifest.json"))
    return {"cached": False, "downloadSeconds": dl, "seconds": round(time.time() - t0), "totalBytes": man["totalBytes"],
            "shards": len(man["shards"])}


def model_card(key: str, user: str, man: dict) -> str:
    m = MODELS[key]
    files = ["manifest.json", man.get("tokenizer", "tokenizer.json")] + [s["file"] for s in man["shards"]]
    ng = man.get("ngram")
    size = man["totalBytes"] + (ng["bytes"] if ng else 0)
    return f"""---
license: apache-2.0
base_model: {m['src']}
tags:
- neuromesh
- abliterated
- uncensored
library_name: neuromesh
---

# {m['title']} — NeuroMesh Q4_0 package

A conversion of [{m['src']}](https://huggingface.co/{m['src']}) (revision `{m['rev'][:7]}`) to the **NeuroMesh**
package format (Q4_0 weights in per-layer shards + `manifest.json` with the SHA-256 of every shard). It is meant for
the NeuroMesh browser / node runtime, which loads it from this repository's `resolve/main/` URL and splits the layers
across several devices; it is **not** a transformers / GGUF checkpoint.

- {m['note']}
- Total {size / 2**30:.2f} GiB in {len(files) + (2 if ng else 0)} files. Every file is verified on load (the manifest pins the
  SHA-256 of each shard{', and `ngram.pages` the SHA-256 of every 16 KiB page of `ngram.bin`' if ng else ''}).
- Manifest URL: `https://huggingface.co/{user}/{m['repo']}/resolve/main/manifest.json`

This is an *abliterated* (refusal-removed) model: it will follow requests the original model would refuse. You are
responsible for how you use it. License: Apache-2.0, inherited from the base model; all credit for the weights goes to
{m['credit']}.
"""


@app.function(volumes=VOLS, cpu=4, memory=8192, timeout=10800, secrets=[modal.Secret.from_name("hf-token")])
def publish(key: str) -> dict:
    from huggingface_hub import HfApi

    m = MODELS[key]
    for v in VOLS.values():
        v.reload()
    man = json.load(open(f"{m['pkg']}/manifest.json"))
    api = HfApi(token=hf_token())
    user = api.whoami()["name"]
    repo = f"{user}/{m['repo']}"
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    stage = f"/tmp/card-{key}"
    os.makedirs(stage, exist_ok=True)
    open(f"{stage}/README.md", "w", encoding="utf-8").write(model_card(key, user, man))
    api.upload_file(path_or_fileobj=f"{stage}/README.md", path_in_repo="README.md", repo_id=repo,
                    commit_message="model card")
    t0 = time.time()
    # one commit; large files go through Xet storage, unchanged files (same hash) are not re-sent
    api.upload_folder(folder_path=m["pkg"], repo_id=repo, repo_type="model", ignore_patterns=[".cache/**"],
                      commit_message=f"NeuroMesh Q4_0 package of {m['src']}")
    return {"repo": repo, "url": f"https://huggingface.co/{repo}/resolve/main/manifest.json",
            "uploadSeconds": round(time.time() - t0), "bytes": man["totalBytes"] + (man.get("ngram") or {}).get("bytes", 0)}


@app.local_entrypoint()
def main(step: str = "all", model: str = ""):
    out = HERE / "results" / "hf-publish.json"
    out.parent.mkdir(exist_ok=True)
    state = json.loads(out.read_text()) if out.exists() else {}
    if step in ("all", "convert-small"):
        state["convert-small"] = convert_hf.remote("small")
        print("convert-small:", state["convert-small"])
    if step in ("all", "convert-nanbeige"):
        state["convert-nanbeige"] = convert_hf.remote("nanbeige")
        print("convert-nanbeige:", state["convert-nanbeige"])
    if step in ("all", "publish"):
        keys = [model] if model else list(MODELS)
        for r in publish.map(keys):
            state[f"publish-{r['repo']}"] = r
            print("published:", r)
    out.write_text(json.dumps(state, indent=1))
