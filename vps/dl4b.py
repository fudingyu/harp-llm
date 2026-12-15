# -*- coding: utf-8 -*-
"""下载 Qwen3.5-4B HF 权重(经 hf-mirror)。"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import snapshot_download  # noqa: E402

p = snapshot_download(
    "Qwen/Qwen3.5-4B",
    local_dir="model/Qwen3.5-4B-hf",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    max_workers=4,
)
print("DONE", p, flush=True)
