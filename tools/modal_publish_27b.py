"""
Optional helpers to publish the converted Q4_0 package from the Modal Volume (never run automatically).

  modal run tools/modal_publish_27b.py::publish_hf --repo <you>/<name> [--private true]
      needs a Modal secret "huggingface" with HF_TOKEN (write access to YOUR account)
  modal run tools/modal_publish_27b.py::publish_r2 --bucket <bucket> [--prefix qwen3.8-27b-q4_0]
      needs a Modal secret "r2" with AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, R2_ENDPOINT (https://<account>.r2.cloudflarestorage.com)

Check the license of the source model (Apache-2.0 derivative) and keep its notices when you redistribute shards.
"""
import subprocess

import modal

PKG = "/vol/qwen3.8-27b-q4_0"
vol = modal.Volume.from_name("neuromesh-m4a", create_if_missing=False)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==2.4.0", "awscli")
app = modal.App("neuromesh-m4a-publish", image=image)


@app.function(volumes={"/vol": vol}, cpu=2, memory=4096, timeout=3600, secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])])
def publish_hf(repo: str, private: bool = True) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True)
    api.upload_folder(folder_path=PKG, repo_id=repo, commit_message="NeuroMesh Q4_0 package (huihui-ai/Huihui-Qwen3.8-27B-abliterated)")
    return f"https://huggingface.co/{repo}"


@app.function(volumes={"/vol": vol}, cpu=2, memory=4096, timeout=3600,
              secrets=[modal.Secret.from_name("r2", required_keys=["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ENDPOINT"])])
def publish_r2(bucket: str, prefix: str = "qwen3.8-27b-q4_0") -> str:
    subprocess.run(f'aws s3 sync {PKG} "s3://{bucket}/{prefix}" --endpoint-url "$R2_ENDPOINT"', shell=True, check=True)
    return f"s3://{bucket}/{prefix}"
