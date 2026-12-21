# CD-MCR 大模型评测套件（`A800 80GB` 专用：`Qwen3.5-27B` + `gemma-4-31B-it`）

本仓库为 **NVIDIA A800 80GB**（自动适配 `1 / 2 / 4` 张卡）开箱即用的零配置评测工程，仅运行以下两个旗舰大模型上的最终方法 `CDMCR_Full`：

1. **`Qwen/Qwen3.5-27B`**：`sci4750`（`4,750` 题）+ `comp9344_server`（`9,344` 题）
2. **`google/gemma-4-31B-it`**：`sci4750`（`4,750` 题）+ `comp9344_server`（`9,344` 题）

---

## 一、从 0 到跑完的一键运行命令（直接复制以下 4 行即可）

```bash
git clone https://github.com/Luo1Yan/cdmcr-a800-eval.git
cd cdmcr-a800-eval
nohup bash run_a800_80g.sh > master_a800.log 2>&1 &
tail -f master_a800.log
```

> *提示：`tail -f master_a800.log` 仅用于实时查看进度日志，看到正常开始下载/推理后，随时按 `Ctrl + C` 退出查看或直接关掉终端窗口，后台任务不会中断。*

---

## 二、脚本会自动完成哪些步骤（无需手动配环境或下数据）

1. **自动识别 GPU Python 环境并补齐依赖**：自动扫描机器上带 CUDA `PyTorch` 的 Conda / 系统 Python 环境，通过国内清华源自动安装或升级 `transformers>=5.27.0`、`modelscope`、`accelerate` 及 `Qwen3.5` 加速算子 `flash-linear-attention`。
2. **自带全量离线数据集（`14,094` 题）**：全部 5 个数据集（`MedQA_USMLE`、`SciBench`、`ChemBench`、`Compositional_Celebrities`、`LogiQA`）已直接内置在 `data/` 目录下，无需联网下载任何数据集。
3. **自动选择大硬盘并国内满速下载权重**：
   - 若代码克隆在容量较小的系统盘（如 `/root` `< 85 GB`），脚本会自动检测并将模型缓存挂载到剩余空间最大的数据盘（如 `/root/autodl-tmp`、`/workspace`、`/data` 等）；
   - 仅按需下载 `Qwen3.5-27B` 与 `gemma-4-31B-it` 两个模型（优先走国内 **魔搭社区 ModelScope** 满速直连，免登录免 Token；自动回退 `hf-mirror.com` 与 HuggingFace 官方源）；
   - 当磁盘剩余空间 `< 140 GB` 时，跑完 `Qwen3.5-27B` 后会自动清理其权重文件再下载 `gemma-4-31B-it`，只需约 **`75 GB`** 可用磁盘即可跑完全程。
4. **多卡自动并行与断点续跑**：
   - `1` 张卡：自动顺序跑完 4 项任务；
   - `2` 张卡：双卡同时并行跑 `27B` 的两套数据，跑完再双卡并行跑 `31B` 的两套数据；
   - `4` 张卡（且磁盘 `>= 140 GB`）：4 张卡同时并行跑 4 项任务；
   - 中途若意外中断，重新执行 `nohup bash run_a800_80g.sh > master_a800.log 2>&1 &` 会自动从 `ckpt_CDMCR_Full.json` 断点处续跑。

---

## 三、跑完后需要发回的文件

日志末尾出现 `=== ALL 27B & 31B TASKS COMPLETE! ===` 后，直接把仓库根目录下自动打包生成的单个结果压缩包发回即可：

- **`cdmcr_a800_27b_31b_results.tar.gz`**（体积约十几 MB，内含全部 4 个 `results_*` 目录及 `logs/` 日志）
