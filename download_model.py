#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resilient Live Model Downloader & Shard-Integrity Verifier for A800-80GB Servers.
Strictly scoped to the two flagship models (verified open & un-gated on both ModelScope and HuggingFace):
  - `Qwen3.5-27B`     (`Qwen/Qwen3.5-27B`)
  - `gemma-4-31B-it`  (`google/gemma-4-31B-it`)

Download fallback order (optimized for Mainland China & global servers alike):
  1. ModelScope (`modelscope.cn` high-speed domestic CDN, zero token required)
  2. HuggingFace Mirror (`https://hf-mirror.com`, zero token required)
  3. HuggingFace Official Hub (`https://huggingface.co`, zero token required)
Verifies `config.json`, tokenizer files, and every `.safetensors` shard in `model.safetensors.index.json`.
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple


MODEL_REGISTRY: Dict[str, Tuple[str, List[str]]] = {
    "Qwen3.5-27B":    ("Qwen/Qwen3.5-27B",       ["Qwen/Qwen3.5-27B"]),
    "gemma-4-31B-it": ("google/gemma-4-31B-it", ["google/gemma-4-31B-it"]),
}


def is_model_complete(mdir: str) -> bool:
    if not os.path.isdir(mdir):
        return False
    cfg_p = os.path.join(mdir, "config.json")
    tok_ok = (
        os.path.isfile(os.path.join(mdir, "tokenizer.json"))
        or os.path.isfile(os.path.join(mdir, "tokenizer.model"))
        or os.path.isfile(os.path.join(mdir, "tokenizer_config.json"))
    )
    if not (os.path.isfile(cfg_p) and tok_ok):
        return False
    idx_p = os.path.join(mdir, "model.safetensors.index.json")
    single_p = os.path.join(mdir, "model.safetensors")
    if os.path.isfile(idx_p):
        try:
            idx = json.load(open(idx_p, "r", encoding="utf-8"))
        except Exception:
            return False
        shards = sorted(set(idx.get("weight_map", {}).values()))
        return len(shards) > 0 and all(
            os.path.isfile(os.path.join(mdir, s)) and os.path.getsize(os.path.join(mdir, s)) > 1024
            for s in shards
        )
    return os.path.isfile(single_p) and os.path.getsize(single_p) > 1024 * 1024


def ensure_model_downloaded(model_key: str, models_root: str, hf_cache: str) -> str:
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_key={model_key!r}; supported={list(MODEL_REGISTRY)}")
    hf_repo, ms_candidates = MODEL_REGISTRY[model_key]
    dst_dir = os.path.join(models_root, model_key)

    if is_model_complete(dst_dir):
        n_st = len(glob.glob(os.path.join(dst_dir, "*.safetensors")))
        print(f"[MODEL-READY] {model_key} already complete at {dst_dir} ({n_st} safetensor shard(s)).", flush=True)
        return dst_dir

    os.makedirs(dst_dir, exist_ok=True)
    os.makedirs(hf_cache, exist_ok=True)
    errors: List[str] = []

    prefer_hf = os.environ.get("PREFER_HF_FIRST", "0") == "1"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    def _try_modelscope() -> bool:
        try:
            from modelscope.hub.snapshot_download import snapshot_download as ms_download  # type: ignore
        except Exception as exc:
            errors.append(f"modelscope import: {exc}")
            return False
        for ms_id in ms_candidates:
            try:
                print(f"[DOWNLOAD-MODELSCOPE] {ms_id} -> {dst_dir} ...", flush=True)
                ms_download(model_id=ms_id, local_dir=dst_dir)
                if is_model_complete(dst_dir):
                    return True
            except Exception as exc:
                errors.append(f"modelscope({ms_id}): {exc}")
        return False

    def _try_hf_endpoints() -> bool:
        try:
            from huggingface_hub import snapshot_download
        except Exception as exc:
            errors.append(f"huggingface_hub import: {exc}")
            return False
        endpoints: List[str] = []
        if os.environ.get("HF_ENDPOINT"):
            endpoints.append(os.environ["HF_ENDPOINT"])
        for ep in ("https://hf-mirror.com", "https://huggingface.co"):
            if ep not in endpoints:
                endpoints.append(ep)
        for ep in endpoints:
            try:
                print(f"[DOWNLOAD-HF] {hf_repo} via {ep} -> {dst_dir} ...", flush=True)
                try:
                    snapshot_download(
                        repo_id=hf_repo,
                        local_dir=dst_dir,
                        cache_dir=hf_cache,
                        endpoint=ep,
                        token=hf_token,
                        max_workers=4,
                    )
                except TypeError:
                    os.environ["HF_ENDPOINT"] = ep
                    snapshot_download(
                        repo_id=hf_repo,
                        local_dir=dst_dir,
                        cache_dir=hf_cache,
                        token=hf_token,
                        max_workers=4,
                    )
                if is_model_complete(dst_dir):
                    return True
            except Exception as exc:
                errors.append(f"hf({ep}, {hf_repo}): {exc}")
        return False

    ok = (_try_hf_endpoints() or _try_modelscope()) if prefer_hf else (_try_modelscope() or _try_hf_endpoints())
    if not ok or (not is_model_complete(dst_dir)):
        err_msg = " | ".join(errors[-6:])
        raise RuntimeError(f"Failed to download complete weights for {model_key} ({hf_repo}) into {dst_dir}: {err_msg}")

    n_st = len(glob.glob(os.path.join(dst_dir, "*.safetensors")))
    print(f"[DOWNLOAD-OK] Verified complete weights for {model_key} at {dst_dir} ({n_st} safetensor shard(s)).", flush=True)
    return dst_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & verify Qwen3.5-27B and gemma-4-31B-it weights on A800 servers")
    ap.add_argument("--model_key", type=str, default="all", help="'all', 'Qwen3.5-27B', 'gemma-4-31B-it', or comma-separated")
    ap.add_argument("--models_root", type=str, required=True)
    ap.add_argument("--hf_cache", type=str, required=True)
    args = ap.parse_args()

    if args.model_key.strip().lower() in ("all", "both", "27b_31b"):
        keys = list(MODEL_REGISTRY.keys())
    else:
        keys = [k.strip() for k in args.model_key.split(",") if k.strip()]

    for k in keys:
        ensure_model_downloaded(k, args.models_root, args.hf_cache)


if __name__ == "__main__":
    main()
