#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full `main()` End-to-End CPU (`fp32` + `bf16`) + `spawn` Supervisor + Cross-Architecture (`Qwen2`, `Qwen3.5` GatedDeltaNet, `Gemma-4` PLE/Shared-KV/SlidingWindow/Softcap=30.0)
+ Full Manifest Self-Grading (`4,750 + 9,344 + 300` items) + Negative Corruption Verification Suite for `acl2027_cdmcr_formal`.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import analyze_cdmcr_formal as an_mod
import ccr_math_core as cm
import run_cdmcr_ablation as r_mod


def _load_or_build_test_tokenizer(dst_dir: str) -> Any:
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    for cdir in ("/home/luoyan/hf_fast_cache", r"F:\huancun\huggingface\hub"):
        if os.path.isdir(cdir):
            try:
                tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", cache_dir=cdir, local_files_only=True)
                tok.save_pretrained(dst_dir)
                return AutoTokenizer.from_pretrained(dst_dir)
            except Exception:
                pass
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    base_tokens = [
        "<pad>", "<eos>", "<bos>", "<unk>", "<end_of_turn>", "<|im_end|>",
        "\n", "[", "]", "[ANSWER]", "[/ANSWER]", "Final", "Answer:",
        "A", "B", "C", "D", "Yes", "No", "1", "2", "3.5", "+1-809", "Kabul", "Afganistán",
    ]
    while len(base_tokens) < 256:
        base_tokens.append(f"tok_{len(base_tokens)}")
    vocab = {t: i for i, t in enumerate(base_tokens)}
    tk = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = WhitespaceSplit()
    ftok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        chat_template="{% for m in messages %}{{ m['content'] }}\n{% endfor %}",
    )
    ftok.save_pretrained(dst_dir)
    return AutoTokenizer.from_pretrained(dst_dir)


def _save_tiny_test_checkpoints(tmp_root: str) -> Dict[str, str]:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    qwen_dir = os.path.join(tmp_root, "tiny_qwen")
    os.makedirs(qwen_dir, exist_ok=True)
    tok = _load_or_build_test_tokenizer(qwen_dir)
    v_len = len(tok)
    eos_id = int(tok.eos_token_id) if isinstance(tok.eos_token_id, int) else 1
    pad_id = int(tok.pad_token_id) if isinstance(tok.pad_token_id, int) else eos_id

    torch.manual_seed(2027)
    qcfg = Qwen2Config(
        vocab_size=v_len,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )
    Qwen2ForCausalLM(qcfg).eval().save_pretrained(qwen_dir)
    paths = {"qwen2": qwen_dir}

    try:
        from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
        q35_dir = os.path.join(tmp_root, "tiny_qwen35")
        os.makedirs(q35_dir, exist_ok=True)
        tok.save_pretrained(q35_dir)
        torch.manual_seed(2029)
        q35t = Qwen3_5TextConfig(
            vocab_size=v_len,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_conv_kernel_dim=4,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=q35t)).eval().save_pretrained(q35_dir)
        paths["qwen35"] = q35_dir
    except Exception as exc:
        print(f"[WARN] Qwen3_5 not available ({exc})", flush=True)

    try:
        from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
        gemma_dir = os.path.join(tmp_root, "tiny_gemma4")
        os.makedirs(gemma_dir, exist_ok=True)
        tok.save_pretrained(gemma_dir)
        torch.manual_seed(2028)
        gtcfg = Gemma4TextConfig(
            vocab_size=v_len,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=6,
            final_logit_softcapping=30.0,
            hidden_size_per_layer_input=8,
            vocab_size_per_layer_input=v_len,
            num_kv_shared_layers=2,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        Gemma4ForConditionalGeneration(Gemma4Config(text_config=gtcfg)).eval().save_pretrained(gemma_dir)
        paths["gemma4"] = gemma_dir
    except Exception as exc:
        print(f"[WARN] Gemma4 not available ({exc})", flush=True)

    return paths


def _run_negative_corruption_tests(model_dir: str) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    mdl = r_mod.load_frozen_language_model(model_dir, torch.float32, model_dir, torch.device("cpu"))
    ok_info = r_mod.run_preflight_invariance_checks(mdl, tok, torch.device("cpu"))

    orig_restore = r_mod.restore_stashed_full_kv
    def _broken_restore(stash: Dict[str, Any]) -> Any:
        kv = orig_restore(stash)
        if hasattr(kv, "layers"):
            for lyr in kv.layers:
                k = getattr(lyr, "keys", None)
                if isinstance(k, torch.Tensor) and k.numel() > 0:
                    lyr.keys = torch.randn_like(k) * 50.0
        elif hasattr(kv, "key_cache"):
            for i, k in enumerate(kv.key_cache):
                if isinstance(k, torch.Tensor) and k.numel() > 0:
                    kv.key_cache[i] = torch.randn_like(k) * 50.0
        return kv

    caught_slice = False
    r_mod.restore_stashed_full_kv = _broken_restore
    try:
        r_mod.run_preflight_invariance_checks(mdl, tok, torch.device("cpu"))
    except AssertionError:
        caught_slice = True
    finally:
        r_mod.restore_stashed_full_kv = orig_restore
    assert caught_slice, "Negative Test 1 FAILED!"

    orig_cursor = r_mod._build_1row_bundle_from_cursor
    def _broken_cursor(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        bnd = orig_cursor(*args, **kwargs)
        kv = bnd["kv"]
        if hasattr(kv, "layers"):
            for lyr in kv.layers:
                k = getattr(lyr, "keys", None)
                if isinstance(k, torch.Tensor) and k.numel() > 0:
                    lyr.keys = torch.randn_like(k) * 50.0
        return bnd

    caught_cursor = False
    r_mod._build_1row_bundle_from_cursor = _broken_cursor
    try:
        r_mod.run_preflight_invariance_checks(mdl, tok, torch.device("cpu"))
    except AssertionError:
        caught_cursor = True
    finally:
        r_mod._build_1row_bundle_from_cursor = orig_cursor
    assert caught_cursor, "Negative Test 2 FAILED!"

    caught_leak = False
    try:
        r_mod.run_cmi_msb_blind_inference(
            method_name="CDMCR_Full",
            blind_items=[{"uid": "x", "qtype": "open_qa", "gold_text": "SECRET"}],
            suite="comp9344_server",
            model=mdl,
            tokenizer=tok,
            catcher=None,  # type: ignore[arg-type]
            newline_ids=set(),
            eos_ids={1},
            suppress_ids=[],
            device=torch.device("cpu"),
            batch_size=1,
            max_new_tokens=4,
            ckpt_path="unused.json",
        )
    except AssertionError:
        caught_leak = True
    assert caught_leak, "Negative Test 3 FAILED!"

    del mdl
    return {
        "positive_preflight": ok_info,
        "caught_corrupted_slice_restore": caught_slice,
        "caught_corrupted_prefix_cursor": caught_cursor,
        "caught_gold_key_leak": caught_leak,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt_dir", type=str, default=None)
    args = ap.parse_args()

    assert not torch.cuda.is_available(), "CPU smoke test MUST run with CUDA disabled (`CUDA_VISIBLE_DEVICES=-1`)!"

    sci_items = r_mod.load_suite_manifest("sci4750", None, THIS_DIR)
    comp_srv = r_mod.load_suite_manifest("comp9344_server", None, THIS_DIR)
    comp_sml = r_mod.load_suite_manifest("comp9344_small", None, THIS_DIR)
    l300 = r_mod.load_suite_manifest("local300_5bench", None, THIS_DIR)
    assert len(sci_items) == 4750 and len(comp_srv) == 9344 and len(comp_sml) == 9344 and len(l300) == 300

    smoke_runs: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        ckpts = _save_tiny_test_checkpoints(tmp_dir)
        q_arch = "qwen35" if "qwen35" in ckpts else "qwen2"
        g_arch = "gemma4" if "gemma4" in ckpts else q_arch

        neg_q2 = _run_negative_corruption_tests(ckpts["qwen2"])
        neg_q35 = _run_negative_corruption_tests(ckpts["qwen35"]) if "qwen35" in ckpts else None
        neg_g4 = _run_negative_corruption_tests(ckpts["gemma4"]) if "gemma4" in ckpts else None

        test_matrix = [
            ("sci4750", q_arch, "fp32", 0.0),
            ("sci4750", g_arch, "bf16", 0.0),
            ("comp9344_server", q_arch, "fp32", 0.0),
            ("comp9344_small", g_arch, "bf16", 3.0),
        ]

        for idx_run, (suite_m, arch_k, dt_m, to_min) in enumerate(test_matrix):
            odir = os.path.join(tmp_dir, f"out_{idx_run}_{suite_m}_{arch_k}_{dt_m}")
            rf = os.path.join(odir, "ready.txt")
            cmd = [
                sys.executable,
                os.path.join(THIS_DIR, "run_cdmcr_ablation.py"),
                "--suite", suite_m,
                "--model_id", ckpts[arch_k],
                "--out_dir", odir,
                "--batch_size", "2",
                "--max_new_tokens", "16",
                "--limit_per_bench", "2",
                "--dtype_mode", dt_m,
                "--hard_timeout_min", str(to_min),
                "--worker_ready_file", rf,
                "--methods", "CDMCR_Full",
            ]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            subprocess.check_call(cmd, env=env)

            pf_cdm = os.path.join(odir, "preds_CDMCR_Full.jsonl")
            assert os.path.isfile(pf_cdm) and os.path.isfile(rf)
            rows_cdm = [json.loads(ln) for ln in open(pf_cdm, "r", encoding="utf-8") if ln.strip()]
            exp_n = 6 if suite_m == "sci4750" else 4
            assert len(rows_cdm) == exp_n
            rep = an_mod.analyze_reconciled(odir, None, None)
            assert rep["completed_methods"] == 1
            smoke_runs.append({
                "suite": suite_m,
                "arch": arch_k,
                "dtype_mode": dt_m,
                "hard_timeout_min": to_min,
                "items": len(rows_cdm),
                "avg_gen_tokens": rep["methods"]["CDMCR_Full"]["avg_gen_tokens"],
                "avg_probe_tokens": rep["methods"]["CDMCR_Full"]["avg_probe_tokens"],
            })

    receipt = {
        "workspace_dir": THIS_DIR,
        "cuda_available": torch.cuda.is_available(),
        "manifest_counts": {"sci4750": len(sci_items), "comp9344": len(comp_srv), "local300_5bench": len(l300)},
        "smoke_runs": smoke_runs,
        "negative_tests_qwen2": neg_q2,
        "negative_tests_qwen35": neg_q35,
        "negative_tests_gemma4": neg_g4,
        "status": "ALL_PASS",
    }
    if args.receipt_dir:
        os.makedirs(args.receipt_dir, exist_ok=True)
        with open(os.path.join(args.receipt_dir, "smoke_summary.json"), "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
        with open(os.path.join(args.receipt_dir, "negative_corruption_test.json"), "w", encoding="utf-8") as f:
            json.dump({"qwen2": neg_q2, "qwen35": neg_q35, "gemma4": neg_g4}, f, indent=2)
        with open(os.path.join(args.receipt_dir, "preflight_offline.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "qwen2": neg_q2["positive_preflight"],
                    "qwen35": (neg_q35["positive_preflight"] if neg_q35 else None),
                    "gemma4": (neg_g4["positive_preflight"] if neg_g4 else None),
                },
                f,
                indent=2,
            )

    print("[VERIFY_CDMCR_FORMAL_SMOKE_ALL_PASS]", json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
