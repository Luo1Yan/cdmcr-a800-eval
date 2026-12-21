# CD-MCR A800-80GB Self-Contained Evaluation Suite

Self-contained multi-benchmark evaluation repository for **NVIDIA A800 80GB** (1 / 2 / 4 / 8 GPUs):
- **All 5 benchmark datasets (`14,094` items total) are bundled directly inside `data/`** (`MedQA_USMLE`, `SciBench`, `ChemBench`, `Compositional_Celebrities`, `LogiQA`) — zero external dataset downloads required.
- **Automatic live model weight downloader (`download_model.py`)**: downloads frozen `Qwen3.5` (`2B / 4B / 9B / 27B`) and `Gemma-4` (`E2B / E4B / 12B / 31B`) weights on demand via **ModelScope** (high-speed domestic CDN) → **`hf-mirror.com`** → **HuggingFace Hub**, with full `.safetensors` shard-completeness verification.
- **Auto-scales across 1 / 2 / 4 / 8 GPUs**, supports automatic checkpoint resume (`ckpt_*.json`), and packs all results into a single `cdmcr_a800_results.tar.gz` file upon completion.

---

## 1. One-Command Quick Start (Recommended with `nohup` or `tmux`)

```bash
git clone https://github.com/Luo1Yan/cdmcr-a800-eval.git
cd cdmcr-a800-eval
nohup bash run_a800_80g.sh > master_a800.log 2>&1 &
tail -f master_a800.log
```

When finished, send back **`cdmcr_a800_results.tar.gz`** generated in the repository root.

---

## 2. Optional Run Modes (Zero Code Edits Needed)

1. **Default (`TASK_PROFILE=default_a800`)** — runs locked `CDMCR_Full` across the model matrix (largest `27B / 31B / 12B / 9B` models first) + missing `sci4750` 8 external baselines (`Direct`, `CoT`, `Plan_and_Solve`, `Self_Ask`, `Dynamic_Shortcut`, `PID_Steering`, `DoLa`, `Soft_Thinking`) on `12B / E4B / E2B / 2B`:
   ```bash
   bash run_a800_80g.sh
   ```
2. **Skip models already completed elsewhere (e.g. `Qwen3.5-4B` and `Qwen3.5-2B`)**:
   ```bash
   SKIP_MODELS="Qwen3.5-4B,Qwen3.5-2B" bash run_a800_80g.sh
   ```
3. **Run ONLY our method (`CDMCR_Full`)**:
   ```bash
   TASK_PROFILE=cdmcr_only bash run_a800_80g.sh
   ```
4. **Run ONLY specific models**:
   ```bash
   ONLY_MODELS="Qwen3.5-27B,gemma-4-31B-it,gemma-4-12B-it" bash run_a800_80g.sh
   ```
5. **Low-disk mode (auto-deletes a model's weights once its tasks complete if free disk `< 120 GB`)**:
   ```bash
   AUTO_CLEAN_MODELS=1 bash run_a800_80g.sh
   ```
