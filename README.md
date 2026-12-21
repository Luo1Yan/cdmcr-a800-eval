# CD-MCR A800-80GB Evaluation (`Qwen3.5-27B` & `gemma-4-31B-it` Only)

Self-contained evaluation repository for **NVIDIA A800 80GB** (auto-scales across 1 / 2 / 4 GPUs), strictly scoped to **2 models × 2 suites (`CDMCR_Full` only)**:
1. **`Qwen/Qwen3.5-27B`** on `sci4750` (`4,750` items) & `comp9344_server` (`9,344` items)
2. **`google/gemma-4-31B-it`** on `sci4750` (`4,750` items) & `comp9344_server` (`9,344` items)

- **All 5 benchmark datasets (`14,094` items total) are bundled directly inside `data/`** — zero external dataset downloads required.
- **Automatic live model weight downloader (`download_model.py`)**: downloads ONLY `Qwen3.5-27B` and `gemma-4-31B-it` on demand via **ModelScope** (high-speed domestic CDN) → **`hf-mirror.com`** → **HuggingFace Hub**, with full `.safetensors` shard verification (and auto-frees the first model's weights if free disk `< 140 GB`).

---

## One-Command Quick Start

```bash
git clone https://github.com/Luo1Yan/cdmcr-a800-eval.git
cd cdmcr-a800-eval
nohup bash run_a800_80g.sh > master_a800.log 2>&1 &
tail -f master_a800.log
```

When finished, send back **`cdmcr_a800_27b_31b_results.tar.gz`** generated in the repository root.
