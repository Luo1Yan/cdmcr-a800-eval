#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ACL 2027 Official Multi-Architecture External-Baseline Evaluation Suite (Isolated Small-Model / Colab Runner)
for:
  1. `Compositional_Celebrities` (`hwchase17/compositional_celebrities`, full official `8,693` items)
  2. `LogiQA` (`lucasmccabe/logiqa`, full official `test` split = `651` items)
Total = `9,344` items (100% deterministic grading, zero sub-sampling in full mode, zero LLM judge).

Evaluates the 8 locked external baselines (`Direct` + 7 test-time baselines in Table 1):
  1. `Direct`           - Direct final answer without intermediate reasoning
  2. `CoT`              - Standard Chain-of-Thought (Wei et al., NeurIPS 2022)
  3. `Plan_and_Solve`   - Plan-and-Solve+ zero-shot reasoning (Wang et al., ACL 2023)
  4. `Self_Ask`         - Explicit sub-question decomposition & answering (Press et al., EMNLP Findings 2023)
  5. `Dynamic_Shortcut` - Step-mean hidden convergence & entropy fast-exit CoT (ACL 2026)
  6. `PID_Steering`     - Feedback-controlled hidden-state activation steering (ICLR 2026)
  7. `DoLa`             - Dynamic premature-vs-mature layer contrastive decoding (Chuang et al., ICLR 2024)
  8. `Soft_Thinking`    - Continuous concept-space probability-weighted embedding reasoning (Zhang et al., NeurIPS 2025)

Cross-Architecture Hardened for BOTH `Qwen3.5` (Hybrid GatedDeltaNet + Full Attention) AND
`Gemma-4` (`Gemma4ForConditionalGeneration` with PLE + Shared KV & `Gemma4UnifiedForConditionalGeneration`):
  - Multi-EOS stop set (`tokenizer.eos_token_id` U `generation_config.eos_token_id`, e.g. Gemma-4 `[1, 106, 50]`)
  - Official `suppress_tokens` & thinking-token masking (`enable_thinking=False`)
  - `embed_module(ids)` scaled lookup + continuous `per_layer_inputs` (`PLE`) mixture in `Soft_Thinking`
  - `final_logit_softcapping` alignment (`30.0` on Gemma-4) on premature-layer logits in `DoLa`
"""

import argparse
import gc
import json
import math
import os
import re
import socket
import time
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


DEFAULT_8_BASELINES = [
    "Direct",
    "CoT",
    "Plan_and_Solve",
    "Self_Ask",
    "Dynamic_Shortcut",
    "PID_Steering",
    "DoLa",
    "Soft_Thinking",
]

SUPPORTED_BASELINES = set(DEFAULT_8_BASELINES + ["Chain_of_Draft"])

CONCISE_COT_INSTRUCTION = (
    "Reason step by step concisely through the key facts, intermediate hops, or logical conditions "
    "(keep your reasoning focused and under 220 words, one step per line), then state your final answer inside [ANSWER] ... [/ANSWER]."
)

METHOD_INSTRUCTIONS: Dict[str, str] = {
    "Direct": (
        "Do NOT write intermediate reasoning steps. Output the final answer immediately in the required [ANSWER] ... [/ANSWER] tag."
    ),
    "CoT": CONCISE_COT_INSTRUCTION,
    "Self_Ask": (
        "Solve this concisely (under 220 words) by asking and answering explicit follow-up sub-questions before concluding.\n"
        "Use the format:\n"
        "Are follow up questions needed here: Yes.\n"
        "Follow up: <sub-question 1>\n"
        "Intermediate answer: <answer 1>\n"
        "Follow up: <sub-question 2>\n"
        "Intermediate answer: <answer 2>\n"
        "So the final answer is: [ANSWER] ... [/ANSWER]"
    ),
    "Plan_and_Solve": (
        "Let's first understand the problem, identify the required intermediate facts or logical constraints, "
        "and devise a concise plan. Then, let's carry out the plan step by step "
        "(keep total reasoning focused and under 220 words), "
        "and state your final answer inside [ANSWER] ... [/ANSWER]."
    ),
    "Chain_of_Draft": (
        "Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most per step "
        "(write only essential intermediate entities, facts, or deductions, one short step per line). "
        "Finally, state your final answer inside [ANSWER] ... [/ANSWER]."
    ),
    "DoLa": CONCISE_COT_INSTRUCTION,
    "Soft_Thinking": CONCISE_COT_INSTRUCTION,
    "PID_Steering": CONCISE_COT_INSTRUCTION,
    "Dynamic_Shortcut": CONCISE_COT_INSTRUCTION,
}


# =============================================================================
# 1. Deterministic Extraction & Grading (`open_qa` / `open_alias` + `mcq_single`)
# =============================================================================

def strip_thinking_blocks(text: str) -> str:
    if not text:
        return ""
    s = re.sub(r"<think>.*?</think>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<\|channel>thought.*?<channel\|>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = s.replace("<think>", " ").replace("</think>", " ").replace("<|think|>", " ")
    return s


def normalize_minus_and_commas(s: str) -> str:
    return (
        s.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace(",", "")
    )


def extract_answer_span(text: str) -> str:
    s = strip_thinking_blocks(text)
    if not s:
        return ""
    matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", s, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        cand = matches[-1].strip()
        if cand:
            return cand.splitlines()[0].strip()
    open_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", s, flags=re.IGNORECASE)
    if open_matches:
        cand = open_matches[-1].strip()
        if cand:
            return cand
    sa_matches = re.findall(r"so the final answer is\s*[:\-]?\s*([^\n]+)", s, flags=re.IGNORECASE)
    if sa_matches:
        cand = re.sub(r"\[/?ANSWER\]", "", sa_matches[-1], flags=re.IGNORECASE).strip()
        if cand:
            return cand
    fa_matches = re.findall(r"(?:final answer|the answer)\s*(?:is|:)\s*([^\n]+)", s, flags=re.IGNORECASE)
    if fa_matches:
        cand = re.sub(r"\[/?ANSWER\]", "", fa_matches[-1], flags=re.IGNORECASE).strip()
        if cand:
            return cand
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", s)
    if boxed:
        return boxed[-1].strip()
    tail_lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    if not tail_lines:
        return ""
    last_ln = re.sub(r"^(?:final answer|answer)\s*:\s*", "", tail_lines[-1], flags=re.IGNORECASE).strip()
    return last_ln


def parse_mcq_letters(raw_text: str, valid_letters: Set[str], single_choice: bool = True) -> Set[str]:
    s = strip_thinking_blocks(raw_text)
    if not s:
        return set()
    explicit_matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", s, flags=re.IGNORECASE | re.DOTALL)
    if not explicit_matches:
        explicit_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", s, flags=re.IGNORECASE)
    if not explicit_matches:
        explicit_matches = re.findall(r"\\boxed\{([^{}]+)\}", s)
    if not explicit_matches:
        explicit_matches = re.findall(r"so the final answer is\s*[:\-]?\s*([^\n]+)", s, flags=re.IGNORECASE)

    candidates: List[str] = []
    if explicit_matches:
        ans_box = _clean_outer_wrappers(explicit_matches[-1].strip())
        if single_choice:
            m_lead = re.match(
                r"^(?:option\s+|choice\s+)?\(?([A-Za-z])\)?(?=$|[\.\)\:\-\s,;])",
                ans_box,
                flags=re.IGNORECASE,
            )
            if m_lead and m_lead.group(1).upper() in valid_letters:
                return {m_lead.group(1).upper()}
        if len(ans_box) <= 3:
            tokens = re.findall(r"\b([A-Za-z])\b", ans_box)
            candidates = [t.upper() for t in tokens if t.upper() in valid_letters]
        else:
            tokens = re.findall(r"\b([A-Z])\b", ans_box)
            candidates = [t for t in tokens if t in valid_letters]

    if not candidates:
        tail = s[-260:]
        m = re.findall(
            r"(?:(?:final\s+)?answer\s*(?:is|:)\s*\*?\*?\(?([A-Za-z])\)?(?=$|[\.\)\:\-\s,;\*]))",
            tail,
            flags=re.IGNORECASE,
        )
        candidates = [t.upper() for t in m if t.upper() in valid_letters]

    if not candidates and len(s.strip()) <= 12:
        m_short = re.match(r"^\(?([A-Za-z])\)?[\.\)]?$", s.strip())
        if m_short and m_short.group(1).upper() in valid_letters:
            candidates = [m_short.group(1).upper()]
        else:
            tokens = re.findall(r"\b([A-Z])\b", s.strip())
            candidates = [t for t in tokens if t in valid_letters]

    if not candidates:
        return set()
    if single_choice:
        return {candidates[-1]}
    return set(candidates)


def _clean_outer_wrappers(s: str) -> str:
    x = s.strip()
    x = re.sub(r"^\*+|\*+$", "", x).strip()
    if len(x) >= 2 and ((x[0] == x[-1] and x[0] in ("'", '"', "`")) or (x[0] == "“" and x[-1] == "”")):
        x = x[1:-1].strip()
    x = re.sub(r"\s+", " ", x).strip()
    return x


def _canon_exact(s: str) -> str:
    return _clean_outer_wrappers(s).casefold()


_STROKE_LATIN_MAP = str.maketrans({
    "ł": "l", "Ł": "L",
    "đ": "d", "Đ": "D",
    "ø": "o", "Ø": "O",
    "ß": "ss", "ẞ": "SS",
    "æ": "ae", "Æ": "AE",
    "œ": "oe", "Œ": "OE",
    "ð": "d", "Ð": "D",
    "þ": "th", "Þ": "TH",
})


def _canon_latin_folded(s: str) -> str:
    x = _clean_outer_wrappers(s).translate(_STROKE_LATIN_MAP)
    x = "".join(ch for ch in unicodedata.normalize("NFD", x) if unicodedata.category(ch) != "Mn")
    x = x.casefold()
    x = re.sub(r"^(?:the|a|an)\s+", "", x)
    x = x.replace("-", " ").replace(".", " ")
    x = re.sub(r"[,:;!?]+$", "", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x


def match_single_open_alias(pred_raw_span: str, gold_alias: str, sub_config: str = "") -> bool:
    p_clean = _clean_outer_wrappers(pred_raw_span)
    g_clean = _clean_outer_wrappers(gold_alias)
    if not p_clean or not g_clean:
        return False

    pe = _canon_exact(p_clean)
    ge = _canon_exact(g_clean)
    if pe == ge:
        return True
    if (not ge.endswith(".")) and pe.endswith(".") and pe[:-1].strip() == ge:
        return True

    if sub_config in ("birthplace_rounded_lat", "birthplace_rounded_lng"):
        p_num_s = normalize_minus_and_commas(p_clean)
        m_num = re.search(r"[+-]?\d+(?:\.\d+)?", p_num_s)
        try:
            g_val = float(g_clean)
            if m_num:
                p_val = float(m_num.group(0))
                if re.search(r"(?:\b|\d)\s*°?\s*[SW]\b", p_clean, flags=re.IGNORECASE) and p_val > 0 and g_val < 0:
                    p_val = -p_val
                if abs(p_val - g_val) <= 1e-6:
                    return True
        except ValueError:
            pass
    elif sub_config == "birthplace_callingcode":
        p_cc = re.sub(r"[\s\-]+", "", pe.rstrip(".").lstrip("+"))
        g_cc = re.sub(r"[\s\-]+", "", ge.lstrip("+"))
        if g_cc and p_cc == g_cc:
            return True
    elif sub_config == "birthplace_currency_symbol":
        if pe.rstrip(".") == ge.rstrip("."):
            return True
        if " " in g_clean:
            for g_part in [pt.strip() for pt in g_clean.split() if pt.strip()]:
                if pe.rstrip(".") == _canon_exact(g_part).rstrip("."):
                    return True
    elif sub_config == "birthplace_tld":
        p_tld = "." + pe.rstrip(".").lstrip(".").strip()
        if p_tld == ge:
            return True
    elif sub_config == "birthplace_ccn3":
        p_d = pe.rstrip(".").strip()
        if p_d.isdigit() and ge.isdigit() and int(p_d) == int(ge) and len(p_d) <= 3:
            return True

    p_noparen = re.sub(r"\s*\([^()]{1,40}\)\s*$", "", p_clean).strip()
    if p_noparen and p_noparen != p_clean:
        if match_single_open_alias(p_noparen, g_clean, sub_config):
            return True

    gf = _canon_latin_folded(g_clean)
    if len(gf) >= 2 and any(ch.isalnum() for ch in gf):
        pf = _canon_latin_folded(p_clean)
        if pf == gf:
            return True
        if len(p_clean) <= 90 and any(sep in p_clean for sep in (",", ";", " / ", " and ", " or ")):
            parts = [pt.strip() for pt in re.split(r"[,;/]|\band\b|\bor\b", p_clean, flags=re.IGNORECASE) if pt.strip()]
            if 1 < len(parts) <= 6:
                for pt in parts:
                    if _canon_latin_folded(pt) == gf or _canon_exact(pt) == ge:
                        return True
        if len(p_clean) <= 80 and len(gf) >= 4 and not gf.isdigit():
            if re.search(rf"(?<![\w]){re.escape(gf)}(?![\w])", pf):
                return True

    return False


def _get_clean_gold_aliases(item: Dict[str, Any]) -> List[str]:
    raw_al = item.get("gold_aliases", [])
    out = [str(a).strip() for a in raw_al if a is not None and str(a).strip() != ""]
    if not out and item.get("gold_text"):
        gt = str(item["gold_text"]).strip()
        if gt:
            out.append(gt)
    return out


def grade_item(item: Dict[str, Any], raw_output: str) -> Tuple[bool, str]:
    qtype = item["qtype"]
    if qtype == "mcq_single":
        valid = set(item["valid_letters"])
        pred_set = parse_mcq_letters(raw_output, valid, single_choice=True)
        gold_set = set(item["gold_letters"])
        pred_str = ",".join(sorted(pred_set))
        return (pred_set == gold_set and len(pred_set) == 1), pred_str

    if qtype in ("open_alias", "open_qa"):
        span = _clean_outer_wrappers(extract_answer_span(raw_output))
        gold_aliases = _get_clean_gold_aliases(item)
        if not span or not gold_aliases:
            return False, span
        sub_cfg = item.get("sub_config", "")
        for ga in gold_aliases:
            if match_single_open_alias(span, ga, sub_cfg):
                return True, span
        return False, span

    raise ValueError(f"Unsupported qtype: {qtype!r}")


def verify_self_grading_all9344(items: List[Dict[str, Any]]) -> None:
    """Verify 100% of answerable items pass gold==gold and reject empty/wrong answers."""
    empty_gold_cnt = 0
    for it in items:
        qt = it["qtype"]
        if qt == "mcq_single":
            g = it["gold_letters"][0]
            ok, _ = grade_item(it, f"[ANSWER] {g} [/ANSWER]")
            assert ok, f"MCQ self-grading failed on {it['uid']}"
            wrong = "B" if g != "B" else "A"
            ok_w, _ = grade_item(it, f"[ANSWER] {wrong} [/ANSWER]")
            assert not ok_w, f"MCQ negative self-grading falsely passed on {it['uid']}"
        elif qt in ("open_alias", "open_qa"):
            aliases = _get_clean_gold_aliases(it)
            if not aliases:
                empty_gold_cnt += 1
                ok_e, _ = grade_item(it, "[ANSWER]  [/ANSWER]")
                assert not ok_e, f"Empty gold falsely matched empty output on {it['uid']}"
                continue
            for ga in aliases:
                ok_a, _ = grade_item(it, f"[ANSWER] {ga} [/ANSWER]")
                assert ok_a, f"Open-alias self-grading failed on {it['uid']} alias={ga!r}"
            ok_empty, _ = grade_item(it, "")
            assert not ok_empty, f"Open-alias falsely matched empty output on {it['uid']}"
            ok_bogus, _ = grade_item(it, "[ANSWER] __DEFINITELY_WRONG_SENTINEL_991__ [/ANSWER]")
            assert not ok_bogus, f"Open-alias falsely matched bogus sentinel on {it['uid']}"
    assert empty_gold_cnt <= 5, f"Unexpected empty_gold_cnt={empty_gold_cnt}"


def load_comp_logiqa_manifest(manifest_dir: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    manifest_p = os.path.join(manifest_dir, "comp_logiqa_9344_manifest.json")
    calib_p = os.path.join(manifest_dir, "pid_calibration16.json")
    if not os.path.exists(calib_p):
        calib_p = os.path.join(manifest_dir, "pid_calibration16_logiqa.json")
    if not os.path.exists(manifest_p) or not os.path.exists(calib_p):
        raise FileNotFoundError(f"Missing offline dataset manifest files in {manifest_dir}")
    with open(manifest_p, "r", encoding="utf-8") as f:
        items = json.load(f)
    with open(calib_p, "r", encoding="utf-8") as f:
        calib = json.load(f)
    assert len(items) == 9344, f"Expected 9344 items, got {len(items)}"
    assert len(calib) == 16, f"Expected 16 calibration items, got {len(calib)}"
    verify_self_grading_all9344(items)
    return items, calib


# =============================================================================
# 2. Cross-Architecture Model Loader, Token Masks & KV-Cache Compaction
# =============================================================================

def render_chat_prompt(tokenizer: Any, user_content: str) -> str:
    msgs = [{"role": "user", "content": user_content}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_prompt(tokenizer: Any, item: Dict[str, Any], method: str) -> str:
    m_inst = METHOD_INSTRUCTIONS[method]
    post = item.get("post_condition_text", "").strip()
    mid_blk = f"{post}\n\n" if post else ""
    user_full = (
        f"Problem Statement:\n{item['condition_text']}\n\n"
        f"{mid_blk}"
        f"Instruction:\n{m_inst}\n{item['answer_format_hint']}"
    )
    return render_chat_prompt(tokenizer, user_full)


def sort_items_unified(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        items,
        key=lambda it: (
            0 if it["qtype"] == "mcq_single" else 1,
            len(it["condition_text"]) + len(it.get("post_condition_text", "")),
        ),
    )


def get_true_newline_token_ids(tokenizer: Any) -> Set[int]:
    nl_ids: Set[int] = set()
    for probe_s in ["\n", ".\n", "\n\n", ":\n", ")\n", "]\n", "?\n", "!\n", ";\n"]:
        for tid in tokenizer.encode(probe_s, add_special_tokens=False):
            if "\n" in tokenizer.decode([tid], skip_special_tokens=False):
                nl_ids.add(tid)
    return nl_ids


def get_model_eos_and_suppress_ids(model: Any, tokenizer: Any) -> Tuple[Set[int], List[int]]:
    eos_ids: Set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple, set)):
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    gcfg = getattr(model, "generation_config", None)
    if gcfg is not None:
        ge = getattr(gcfg, "eos_token_id", None)
        if isinstance(ge, (list, tuple, set)):
            eos_ids.update(int(x) for x in ge)
        elif isinstance(ge, int):
            eos_ids.add(int(ge))
    vocab = tokenizer.get_vocab()
    for tok_name in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>"):
        if tok_name in vocab:
            eos_ids.add(int(vocab[tok_name]))

    suppress: Set[int] = set()
    if gcfg is not None:
        st = getattr(gcfg, "suppress_tokens", None)
        if st:
            suppress.update(int(x) for x in st)
    for think_tok in ("<think>", "</think>", "<|think|>"):
        if think_tok in vocab:
            suppress.add(int(vocab[think_tok]))
    suppress -= eos_ids
    return eos_ids, sorted(suppress)


def get_language_backbone(model: Any) -> Any:
    cur = model
    for _ in range(3):
        if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
            cur = cur.base_model.model
        else:
            break
    inner = getattr(cur, "model", cur)
    if hasattr(inner, "language_model"):
        lm = inner.language_model
        return getattr(lm, "model", lm) if hasattr(lm, "layers") is False and hasattr(getattr(lm, "model", None), "layers") else lm
    return inner


def get_decoder_layers(model: Any) -> Any:
    backbone = get_language_backbone(model)
    if hasattr(backbone, "layers"):
        return backbone.layers
    raise RuntimeError(f"Cannot locate decoder layers on {type(model)} (backbone={type(backbone)})")


def get_final_norm(model: Any) -> Any:
    backbone = get_language_backbone(model)
    for attr in ("norm", "final_layernorm", "ln_f"):
        if hasattr(backbone, attr):
            return getattr(backbone, attr)
    raise RuntimeError(f"Cannot locate final norm on {type(model)} (backbone={type(backbone)})")


def get_num_layers(model: Any) -> int:
    return len(get_decoder_layers(model))


def get_final_logit_softcap(model: Any) -> Optional[float]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    tcfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
    sc = getattr(tcfg, "final_logit_softcapping", None)
    return float(sc) if (sc is not None and float(sc) > 0.0) else None


def apply_logit_softcap_if_needed(logits: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    lf = torch.nan_to_num(logits.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    if softcap is None:
        return lf
    return torch.tanh(lf / softcap) * softcap


def compute_safe_ple(model: Any, backbone: Any, token_ids: torch.Tensor) -> torch.Tensor:
    cfg = getattr(model, "config", None)
    tcfg = cfg.get_text_config() if (cfg is not None and hasattr(cfg, "get_text_config")) else getattr(cfg, "text_config", cfg)
    ple_vocab = int(getattr(tcfg, "vocab_size_per_layer_input", 0) or getattr(backbone, "vocab_size_per_layer_input", 0) or 0)
    safe_ids = token_ids.clamp(0, ple_vocab - 1) if ple_vocab > 0 else token_ids
    try:
        return backbone.get_per_layer_inputs(safe_ids, None)
    except TypeError:
        return backbone.get_per_layer_inputs(safe_ids)


def get_cache_from_output(out: Any) -> Any:
    kv = getattr(out, "past_key_values", None)
    if kv is None:
        kv = getattr(out, "cache", None)
    return kv


def load_frozen_language_model(model_id: str, dtype: torch.dtype, hf_cache: str, device: torch.device) -> Any:
    cfg = AutoConfig.from_pretrained(model_id, cache_dir=hf_cache)
    archs = getattr(cfg, "architectures", []) or []
    mtype = str(getattr(cfg, "model_type", "") or "").lower()
    is_quantized = hasattr(cfg, "quantization_config") and cfg.quantization_config is not None
    is_multimodal_wrapper = (
        any("ForConditionalGeneration" in a or "ImageTextToText" in a for a in archs)
        or mtype in ("qwen3_5", "qwen3_5_moe", "gemma4", "gemma4_unified", "gemma3")
    )

    loader_cls = AutoModelForImageTextToText if (is_multimodal_wrapper and AutoModelForImageTextToText is not None) else AutoModelForCausalLM
    load_kwargs: Dict[str, Any] = {"cache_dir": hf_cache, "low_cpu_mem_usage": True}
    used_device_map = False
    if device.type == "cuda":
        if is_quantized:
            load_kwargs["device_map"] = "cuda"
            used_device_map = True
        else:
            try:
                import accelerate  # noqa: F401
                load_kwargs["device_map"] = {"": device}
                used_device_map = True
            except ImportError:
                pass

    try:
        model = loader_cls.from_pretrained(model_id, dtype=dtype, use_kernels=False, **load_kwargs)
    except TypeError:
        try:
            model = loader_cls.from_pretrained(model_id, dtype=dtype, **load_kwargs)
        except (TypeError, ValueError):
            load_kwargs.pop("device_map", None)
            load_kwargs.pop("low_cpu_mem_usage", None)
            used_device_map = False
            try:
                model = loader_cls.from_pretrained(model_id, dtype=dtype, cache_dir=hf_cache)
            except TypeError:
                model = loader_cls.from_pretrained(model_id, torch_dtype=dtype, cache_dir=hf_cache)
    except (ValueError, ImportError, ModuleNotFoundError):
        alt_cls = AutoModelForCausalLM if loader_cls is AutoModelForImageTextToText else AutoModelForImageTextToText
        try:
            if alt_cls is not None:
                model = alt_cls.from_pretrained(model_id, dtype=dtype, use_kernels=False, **load_kwargs)
            else:
                raise ValueError("No alt loader")
        except Exception:
            load_kwargs.pop("device_map", None)
            load_kwargs.pop("low_cpu_mem_usage", None)
            used_device_map = False
            model = loader_cls.from_pretrained(model_id, dtype=dtype, cache_dir=hf_cache)

    inner = getattr(model, "model", None)
    if inner is not None:
        freed_any = False
        for mm_attr in ("visual", "vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            mm_obj = getattr(inner, mm_attr, None)
            if mm_obj is not None and not hasattr(mm_obj, "vocab_offset"):
                setattr(inner, mm_attr, None)
                freed_any = True
        if freed_any:
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    if not is_quantized and not used_device_map:
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gc.collect()
    return model


_IMMUTABLE_CACHE_ATTRS = frozenset({
    "config", "_config", "layers", "key_cache", "value_cache",
    "transformer_layers", "layer_types", "is_sliding", "is_compileable",
    "max_cache_len", "max_batch_size",
})


def _iter_obj_state_keys(obj: Any) -> List[str]:
    keys: Set[str] = set()
    if hasattr(obj, "__dict__"):
        keys.update(obj.__dict__.keys())
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            keys.add(slots)
        else:
            keys.update(slots)
    return sorted(k for k in keys if (not k.startswith("__")) and (k not in _IMMUTABLE_CACHE_ATTRS))


def _infer_cache_batch_size(past_kv: Any) -> Optional[int]:
    if hasattr(past_kv, "layers"):
        for lyr in past_kv.layers:
            k = getattr(lyr, "keys", None)
            if isinstance(k, torch.Tensor) and k.ndim >= 2 and k.numel() > 0:
                return int(k.shape[0])
            for sname in ("conv_states", "recurrent_states", "ssm_states"):
                sv = getattr(lyr, sname, None)
                if isinstance(sv, torch.Tensor) and sv.ndim >= 2 and sv.numel() > 0:
                    return int(sv.shape[0])
                if isinstance(sv, dict):
                    for tv in sv.values():
                        if isinstance(tv, torch.Tensor) and tv.ndim >= 2 and tv.numel() > 0:
                            return int(tv.shape[0])
    if hasattr(past_kv, "key_cache"):
        for k in past_kv.key_cache:
            if isinstance(k, torch.Tensor) and k.ndim >= 2 and k.numel() > 0:
                return int(k.shape[0])
    for sname in ("conv_states", "recurrent_states", "ssm_states"):
        sv = getattr(past_kv, sname, None)
        if isinstance(sv, (list, tuple)):
            for tv in sv:
                if isinstance(tv, torch.Tensor) and tv.ndim >= 2 and tv.numel() > 0:
                    return int(tv.shape[0])
    return None


def _compact_state_tree(val: Any, keep_idx: torch.Tensor, old_b: int, attr_name: str = "") -> Any:
    if isinstance(val, torch.Tensor):
        if val.ndim >= 1 and val.numel() > 0 and val.shape[0] == old_b and (
            val.ndim >= 2 or attr_name in ("cache_seqlens", "seqlens", "seq_lens")
        ):
            return val.index_select(0, keep_idx).contiguous()
        return val
    if isinstance(val, list):
        for i in range(len(val)):
            val[i] = _compact_state_tree(val[i], keep_idx, old_b, attr_name)
        return val
    if isinstance(val, dict):
        for k in list(val.keys()):
            val[k] = _compact_state_tree(val[k], keep_idx, old_b, attr_name)
        return val
    return val


def compact_kv_cache_rows(past_kv: Any, keep_idx: torch.Tensor) -> Any:
    """Slices active batch rows `keep_idx` across full-attention, sliding-window, shared-KV, and linear-attention caches."""
    if past_kv is None:
        return None
    if isinstance(past_kv, tuple):
        return tuple(
            (
                k.index_select(0, keep_idx).contiguous() if (isinstance(k, torch.Tensor) and k.numel() > 0) else k,
                v.index_select(0, keep_idx).contiguous() if (isinstance(v, torch.Tensor) and v.numel() > 0) else v,
            )
            for k, v in past_kv
        )

    old_b = _infer_cache_batch_size(past_kv)
    if old_b is None:
        return past_kv

    handled = False
    if hasattr(past_kv, "key_cache") and isinstance(past_kv.key_cache, list):
        for i in range(len(past_kv.key_cache)):
            kc = past_kv.key_cache[i]
            vc = past_kv.value_cache[i]
            if isinstance(kc, torch.Tensor) and kc.numel() > 0 and kc.shape[0] == old_b:
                past_kv.key_cache[i] = kc.index_select(0, keep_idx).contiguous()
            if isinstance(vc, torch.Tensor) and vc.numel() > 0 and vc.shape[0] == old_b:
                past_kv.value_cache[i] = vc.index_select(0, keep_idx).contiguous()
        handled = True

    for attr in _iter_obj_state_keys(past_kv):
        try:
            val = getattr(past_kv, attr)
        except Exception:
            continue
        new_val = _compact_state_tree(val, keep_idx, old_b, attr)
        if new_val is not val:
            try:
                setattr(past_kv, attr, new_val)
            except Exception:
                pass
        handled = True

    if hasattr(past_kv, "layers") and isinstance(past_kv.layers, (list, tuple)):
        for layer in past_kv.layers:
            if hasattr(layer, "keys") and isinstance(layer.keys, torch.Tensor) and layer.keys.numel() > 0 and layer.keys.shape[0] == old_b:
                layer.keys = layer.keys.index_select(0, keep_idx).contiguous()
                layer.values = layer.values.index_select(0, keep_idx).contiguous()
            for attr in _iter_obj_state_keys(layer):
                if attr in ("keys", "values"):
                    continue
                try:
                    val = getattr(layer, attr)
                except Exception:
                    continue
                new_val = _compact_state_tree(val, keep_idx, old_b, attr)
                if new_val is not val:
                    try:
                        setattr(layer, attr, new_val)
                    except Exception:
                        pass
        handled = True

    if handled:
        return past_kv
    raise RuntimeError(f"Unsupported KV cache type for row compaction: {type(past_kv)}")


# =============================================================================
# 3. Runtime Helpers, Preflight Invariance Check & External Baseline Engine
# =============================================================================

def safe_cuda_sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.synchronize(device)
        except RuntimeError:
            pass


def safe_cuda_empty_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass


def check_stop_tag_window(
    gen_seq: List[int],
    ans_open_pos: List[int],
    orig_b: int,
    tokenizer: Any,
) -> Optional[str]:
    start_idx = ans_open_pos[orig_b] if ans_open_pos[orig_b] >= 0 else max(0, len(gen_seq) - 32)
    cur_txt = tokenizer.decode(gen_seq[start_idx:], skip_special_tokens=False)
    up_txt = cur_txt.upper()
    if "[/ANSWER]" in up_txt:
        return "natural_answer_tag"
    pos_ans = up_txt.rfind("[ANSWER]")
    if pos_ans >= 0:
        if ans_open_pos[orig_b] < 0:
            ans_open_pos[orig_b] = start_idx
        if "\n" in cur_txt[pos_ans + 8 :].strip():
            return "natural_answer_line"
    return None


def iter_adaptive_batches(
    sorted_items: List[Dict[str, Any]],
    base_bs: int,
    model: Any,
    device: torch.device,
) -> List[List[Dict[str, Any]]]:
    if not sorted_items:
        return []
    if device.type != "cuda" or base_bs <= 16:
        return [sorted_items[i : i + base_bs] for i in range(0, len(sorted_items), base_bs)]

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    param_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 ** 3)
    reserve_gb = 2.2 if param_gb < 20.0 else 4.0
    free_budget_gb = max(2.4, total_vram_gb - param_gb - reserve_gb)
    toks_per_gb = 6400.0 if param_gb <= 10.5 else (4200.0 if param_gb <= 16.0 else (3000.0 if param_gb < 20.0 else 1350.0))
    max_batch_toks = int(max(8192.0, free_budget_gb * toks_per_gb))

    chunks: List[List[Dict[str, Any]]] = []
    idx = 0
    n = len(sorted_items)
    while idx < n:
        hi = min(n, idx + base_bs)
        max_chars = max(len(it["condition_text"]) + len(it.get("post_condition_text", "")) for it in sorted_items[idx:hi])
        est_toks = int(max_chars / 3.2) + 105
        allowed_bs = max(6, min(base_bs, max_batch_toks // max(140, est_toks)))
        end_idx = min(n, idx + allowed_bs)
        chunks.append(sorted_items[idx:end_idx])
        idx = end_idx
    return chunks


def topk_jsd(logits_p: torch.Tensor, logits_q: torch.Tensor, topk: int = 32) -> torch.Tensor:
    log_p = F.log_softmax(logits_p.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    k = min(topk, log_p.shape[-1] // 2)
    _, idx_p = torch.topk(log_p, k=k, dim=-1)
    _, idx_q = torch.topk(log_q, k=k, dim=-1)
    idx_union = torch.cat([idx_p, idx_q], dim=-1)
    dup = (idx_q.unsqueeze(-1) == idx_p.unsqueeze(-2)).any(dim=-1)
    keep_mask = torch.cat([torch.ones_like(dup, dtype=torch.bool), ~dup], dim=-1)

    p_g = log_p.gather(-1, idx_union).exp() * keep_mask.float()
    q_g = log_q.gather(-1, idx_union).exp() * keep_mask.float()
    p_rest = (1.0 - p_g.sum(dim=-1, keepdim=True)).clamp_min(1e-9)
    q_rest = (1.0 - q_g.sum(dim=-1, keepdim=True)).clamp_min(1e-9)

    p_part = torch.cat([p_g, p_rest], dim=-1).clamp_min(1e-9)
    q_part = torch.cat([q_g, q_rest], dim=-1).clamp_min(1e-9)
    valid_part = torch.cat([keep_mask, torch.ones((log_p.shape[0], 1), dtype=torch.bool, device=log_p.device)], dim=-1).float()

    m_part = 0.5 * (p_part + q_part)
    kl_pm = (valid_part * p_part * (p_part.log() - m_part.log())).sum(dim=-1)
    kl_qm = (valid_part * q_part * (q_part.log() - m_part.log())).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm)).clamp(0.0, 0.69315)


@torch.no_grad()
def calibrate_pid_vector(
    model: Any,
    tokenizer: Any,
    calib_items: List[Dict[str, str]],
    target_layer: int,
    device: torch.device,
) -> Tuple[torch.Tensor, float]:
    pos_prompts = []
    neg_prompts = []
    for c in calib_items:
        pos_prompts.append(render_chat_prompt(
            tokenizer,
            f"Problem Statement:\n{c['question']}\n\n{c['options']}\n\nInstruction:\nCarefully verify every logical rule and intermediate fact step by step before concluding.",
        ))
        neg_prompts.append(render_chat_prompt(
            tokenizer,
            f"Problem Statement:\n{c['question']}\n\n{c['options']}\n\nInstruction:\nMake an immediate superficial guess based on surface keywords without checking constraints.",
        ))

    captured: Dict[str, torch.Tensor] = {}
    def hook_fn(_mod: Any, _inp: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h[:, -1, :].detach().float()
        return out

    handle = get_decoder_layers(model)[target_layer].register_forward_hook(hook_fn)
    try:
        enc_p = tokenizer(pos_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        pos_ids = (enc_p["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
        model(input_ids=enc_p["input_ids"], attention_mask=enc_p["attention_mask"], position_ids=pos_ids, use_cache=False, logits_to_keep=1)
        h_pos = captured["h"]

        enc_n = tokenizer(neg_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        neg_ids = (enc_n["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
        model(input_ids=enc_n["input_ids"], attention_mask=enc_n["attention_mask"], position_ids=neg_ids, use_cache=False, logits_to_keep=1)
        h_neg = captured["h"]
    finally:
        handle.remove()

    h_pos_unit = F.normalize(h_pos, dim=-1)
    h_neg_unit = F.normalize(h_neg, dim=-1)
    u_hat = F.normalize((h_pos_unit - h_neg_unit).mean(dim=0), dim=0)
    r_star_cos = float((h_pos_unit @ u_hat).mean().item())
    return u_hat, r_star_cos


def strip_answer_tag_from_draft(raw_text: str) -> str:
    s = strip_thinking_blocks(raw_text)
    m = re.search(r"\[ANSWER(?:\]|\b|$)", s, flags=re.IGNORECASE)
    if m:
        s = s[: m.start()]
    s = re.sub(r"(?:\s*Final Answer:\s*)+$", "", s, flags=re.IGNORECASE)
    return s.strip()


def has_closed_or_line_tag(raw_draft: str) -> bool:
    up = raw_draft.upper()
    if "[/ANSWER]" in up:
        return True
    pos = up.rfind("[ANSWER]")
    return pos >= 0 and ("\n" in raw_draft[pos + 8 :].strip())


def needs_short_answer_finalization(it: Dict[str, Any], raw_draft: str, halt_reason: str) -> bool:
    qt = it["qtype"]
    up = raw_draft.upper()
    has_tag = "[ANSWER]" in up
    if halt_reason == "shortcut_halt":
        if qt == "mcq_single":
            return not has_tag
        return "[/ANSWER]" not in up
    if qt == "mcq_single":
        if has_tag:
            return len(parse_mcq_letters(raw_draft, set(it["valid_letters"]), single_choice=True)) == 0
        return True
    if has_tag:
        sp = _clean_outer_wrappers(extract_answer_span(raw_draft))
        return len(sp) == 0
    return not has_closed_or_line_tag(raw_draft)


@torch.no_grad()
def decode_short_answer_batch(
    model: Any,
    tokenizer: Any,
    prefixes: List[str],
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    device: torch.device,
    max_ans_tokens: int = 16,
    batch_size: int = 24,
) -> Tuple[List[str], List[int]]:
    if not prefixes:
        return [], []
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    s_pref = [prefixes[i] for i in order]
    fallback_eos = next(iter(eos_ids)) if eos_ids else 0
    out_txts_ord: List[str] = []
    out_lens_ord: List[int] = []

    eff_s2_bs = max(4, min(batch_size, 24))
    pending_s2 = [s_pref[st : st + eff_s2_bs] for st in range(0, len(s_pref), eff_s2_bs)]
    while pending_s2:
        chunk = pending_s2.pop(0)
        B = len(chunk)
        try:
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            amask = enc["attention_mask"]
            pids = (amask.long().cumsum(-1) - 1).clamp_min(0)
            out = model(input_ids=enc["input_ids"], attention_mask=amask, position_ids=pids, use_cache=True, logits_to_keep=1)
            past_kv = get_cache_from_output(out)
            lg = out.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg = lg.index_fill(-1, suppress_t, float("-inf"))
            nt = torch.argmax(lg, dim=-1)
            del out, enc

            gen_toks: List[List[int]] = [[] for _ in range(B)]
            done = [False] * B
            cur_pos = pids[:, -1:] + 1

            for step in range(max_ans_tokens):
                step_ids: List[int] = []
                for b in range(B):
                    if done[b]:
                        step_ids.append(fallback_eos)
                        continue
                    tid = int(nt[b].item())
                    if tid in eos_ids:
                        done[b] = True
                        step_ids.append(fallback_eos)
                        continue
                    gen_toks[b].append(tid)
                    step_ids.append(tid)
                    s_cur = tokenizer.decode(gen_toks[b], skip_special_tokens=True)
                    if "[/ANSWER]" in s_cur.upper() or ("\n" in s_cur.strip() and len(s_cur.strip()) > 0):
                        done[b] = True
                if all(done) or step == max_ans_tokens - 1:
                    break
                nt_in = torch.tensor(step_ids, dtype=torch.long, device=device).unsqueeze(1)
                amask = torch.cat([amask, torch.ones((B, 1), dtype=amask.dtype, device=device)], dim=1)
                out = model(input_ids=nt_in, attention_mask=amask, position_ids=cur_pos, past_key_values=past_kv, use_cache=True)
                past_kv = get_cache_from_output(out)
                lg = out.logits[:, -1, :]
                if suppress_t is not None and suppress_t.numel() > 0:
                    lg = lg.index_fill(-1, suppress_t, float("-inf"))
                nt = torch.argmax(lg, dim=-1)
                cur_pos = cur_pos + 1
                del out
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            safe_cuda_empty_cache(device)
            if B <= 1:
                raise
            mid_s2 = B // 2
            pending_s2 = [chunk[:mid_s2], chunk[mid_s2:]] + pending_s2
            continue

        del past_kv, amask, pids
        for b in range(B):
            out_txts_ord.append(tokenizer.decode(gen_toks[b], skip_special_tokens=True).strip())
            out_lens_ord.append(len(gen_toks[b]))

    out_txts = [""] * len(prefixes)
    out_lens = [0] * len(prefixes)
    for rank_i, orig_i in enumerate(order):
        out_txts[orig_i] = out_txts_ord[rank_i]
        out_lens[orig_i] = out_lens_ord[rank_i]
    return out_txts, out_lens


@torch.no_grad()
def run_preflight_checks(model: Any, tokenizer: Any, device: torch.device) -> Dict[str, Any]:
    """Verifies active-row KV compaction and scaled `inputs_embeds` (+ PLE on Gemma-4 E) invariance before running."""
    p_pair = [
        render_chat_prompt(tokenizer, "What is the capital of France?"),
        render_chat_prompt(tokenizer, "Passage: All A are B. All B are C. Question: Are all A also C?"),
    ]
    enc = tokenizer(p_pair, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    am = enc["attention_mask"]
    pids = (am.long().cumsum(-1) - 1).clamp_min(0)

    out_a = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pids, use_cache=True, logits_to_keep=1)
    nt = torch.argmax(out_a.logits[:, -1, :], dim=-1, keepdim=True)
    am1 = torch.cat([am, torch.ones((2, 1), dtype=am.dtype, device=device)], dim=1)
    pos1 = pids[:, -1:] + 1
    out_b = model(input_ids=nt, attention_mask=am1, position_ids=pos1, past_key_values=get_cache_from_output(out_a), use_cache=True)
    nt2 = torch.argmax(out_b.logits[:, -1, :], dim=-1, keepdim=True)

    am2_full = torch.cat([am1, torch.ones((2, 1), dtype=am.dtype, device=device)], dim=1)
    ref_lg = model(
        input_ids=nt2, attention_mask=am2_full, position_ids=pos1 + 1,
        past_key_values=get_cache_from_output(out_b), use_cache=False,
    ).logits[1:2, -1, :].float()

    out_a2 = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pids, use_cache=True, logits_to_keep=1)
    out_b2 = model(input_ids=nt, attention_mask=am1, position_ids=pos1, past_key_values=get_cache_from_output(out_a2), use_cache=True)
    keep1 = torch.tensor([1], dtype=torch.long, device=device)
    kv_c = compact_kv_cache_rows(get_cache_from_output(out_b2), keep1)
    am2_c = torch.cat([am1.index_select(0, keep1), torch.ones((1, 1), dtype=am.dtype, device=device)], dim=1)
    pos2_c = pos1.index_select(0, keep1) + 1
    out_c = model(input_ids=nt2[1:2], attention_mask=am2_c, position_ids=pos2_c, past_key_values=kv_c, use_cache=True)
    comp_lg = out_c.logits[:, -1, :].float()

    cos_c = float(F.cosine_similarity(comp_lg, ref_lg, dim=-1).min().item())
    top1_gap = float((ref_lg.max(dim=-1).values - ref_lg.gather(-1, comp_lg.argmax(dim=-1, keepdim=True)).squeeze(-1)).abs().max().item())
    assert cos_c > 0.990 and top1_gap < 2.5, f"Row-compaction preflight failed: cos={cos_c}, top1_gap={top1_gap}"

    emb_mod = model.get_input_embeddings()
    backbone = get_language_backbone(model)
    e_1hot = emb_mod(nt2[1:2])
    ple_kw: Dict[str, Any] = {}
    has_ple = bool(getattr(backbone, "hidden_size_per_layer_input", 0) and hasattr(backbone, "get_per_layer_inputs"))
    if has_ple:
        ple_kw["per_layer_inputs"] = compute_safe_ple(model, backbone, nt2[1:2])

    out_a3 = model(input_ids=enc["input_ids"][1:2], attention_mask=am[1:2], position_ids=pids[1:2], use_cache=True, logits_to_keep=1)
    out_b3 = model(input_ids=nt[1:2], attention_mask=am1[1:2], position_ids=pos1[1:2], past_key_values=get_cache_from_output(out_a3), use_cache=True)
    out_emb = model(
        inputs_embeds=e_1hot, attention_mask=am2_c, position_ids=pos2_c,
        past_key_values=get_cache_from_output(out_b3), use_cache=False, **ple_kw,
    )
    emb_lg = out_emb.logits[:, -1, :].float()
    cos_emb = float(F.cosine_similarity(emb_lg, comp_lg, dim=-1).min().item())
    assert cos_emb > 0.990 and torch.isfinite(emb_lg).all(), f"Scaled inputs_embeds/PLE preflight failed: cos_emb={cos_emb}"

    del enc, out_a, out_b, out_a2, out_b2, out_c, out_a3, out_b3, out_emb
    safe_cuda_empty_cache(device)
    info = {"row_compact_cos": round(cos_c, 6), "embed_1hot_cos": round(cos_emb, 6), "has_ple": has_ple}
    print(f"[PREFLIGHT-OK] {info}", flush=True)
    return info


@torch.no_grad()
def run_external_baseline(
    method: str,
    items: List[Dict[str, Any]],
    calib_items: List[Dict[str, Any]],
    model: Any,
    tokenizer: Any,
    newline_ids: Set[int],
    eos_ids: Set[int],
    suppress_ids: List[int],
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    ckpt_path: str,
) -> Tuple[List[Dict[str, Any]], float]:
    assert method in SUPPORTED_BASELINES, f"Unknown external baseline: {method!r}"
    close_bracket_id = tokenizer.encode("]", add_special_tokens=False)[-1]
    n_layers = get_num_layers(model)
    dec_layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)
    backbone = get_language_backbone(model)
    softcap = get_final_logit_softcap(model)
    has_ple = bool(getattr(backbone, "hidden_size_per_layer_input", 0) and hasattr(backbone, "get_per_layer_inputs"))

    mid_layer = max(1, (2 * n_layers) // 3)
    dola_step = max(2, n_layers // 10)
    dola_layers = sorted(set(max(1, min(n_layers - 2, l)) for l in range(n_layers // 2, (3 * n_layers) // 4 + 1, dola_step)))
    suppress_t = torch.tensor(suppress_ids, dtype=torch.long, device=device) if suppress_ids else None

    sorted_items = sort_items_unified(items)
    eff_bs = min(batch_size * 2, 256) if method == "Direct" else (max(6, int(batch_size * 0.75)) if method == "DoLa" else batch_size)
    budget = 48 if method == "Direct" else max_new_tokens

    draft_by_uid: Dict[str, str] = {}
    tok_cnt_by_uid: Dict[str, int] = {}
    halt_reason_by_uid: Dict[str, str] = {}
    accumulated_sec = 0.0

    if os.path.exists(ckpt_path):
        saved = json.load(open(ckpt_path, "r", encoding="utf-8"))
        draft_by_uid = saved["draft_by_uid"]
        tok_cnt_by_uid = {k: int(v) for k, v in saved["tok_cnt_by_uid"].items()}
        halt_reason_by_uid = saved["halt_reason_by_uid"]
        accumulated_sec = float(saved["accumulated_sec"])
        print(f"  [{method}] Resumed Stage-1 checkpoint ({len(draft_by_uid)}/{len(items)} items, {accumulated_sec:.1f}s)", flush=True)

    remaining_items = [it for it in sorted_items if it["uid"] not in draft_by_uid]
    safe_cuda_sync(device)
    t_seg_start = time.perf_counter()

    pid_params: Optional[Tuple[torch.Tensor, float]] = None
    if method == "PID_Steering" and remaining_items:
        pid_params = calibrate_pid_vector(model, tokenizer, calib_items, mid_layer, device)

    embed_mod = model.get_input_embeddings() if method == "Soft_Thinking" else None

    pending_chunks = iter_adaptive_batches(remaining_items, eff_bs, model, device)
    b_idx_chunk = 0
    while pending_chunks:
        batch_it = pending_chunks.pop(0)
        B0 = len(batch_it)
        prompts = [build_prompt(tokenizer, it, method) for it in batch_it]

        hook_handles: List[Any] = []
        hook_cache: Dict[int, torch.Tensor] = {}
        try:
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            amask = enc["attention_mask"]
            pids = (amask.long().cumsum(-1) - 1).clamp_min(0)

            pid_state: Dict[str, Any] = {
                "active": False,
                "I": torch.zeros(B0, dtype=torch.float32, device=device),
                "prev_err": torch.zeros(B0, dtype=torch.float32, device=device),
            }

            if method == "DoLa":
                for dl in dola_layers:
                    def _mk_dl(lid: int):
                        def _fn(_m: Any, _i: Any, out: Any) -> None:
                            h = out[0] if isinstance(out, tuple) else out
                            hook_cache[lid] = h[:, -1, :].detach()
                        return _fn
                    hook_handles.append(dec_layers[dl].register_forward_hook(_mk_dl(dl)))
            elif method in ("Dynamic_Shortcut", "PID_Steering"):
                def _mid_fn(_m: Any, _i: Any, out: Any) -> Any:
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    if method == "PID_Steering" and pid_state["active"] and h.shape[1] == 1 and pid_params is not None:
                        u_hat, r_star_cos = pid_params
                        h_cur = h[:, 0, :].float()
                        orig_norm = h_cur.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        cos_cur = ((h_cur / orig_norm) * u_hat.unsqueeze(0)).sum(dim=-1)
                        err = (r_star_cos - cos_cur).clamp(-0.30, 0.30)
                        integ = (0.85 * pid_state["I"] + err).clamp(-0.60, 0.60)
                        deriv = err - pid_state["prev_err"]
                        pid_state["I"] = integ
                        pid_state["prev_err"] = err
                        ctrl = (0.14 * err + 0.03 * integ + 0.04 * deriv).clamp(-0.10, 0.10).unsqueeze(-1)
                        h_mod = F.normalize(h_cur + ctrl * orig_norm * u_hat.unsqueeze(0), dim=-1) * orig_norm
                        h_new = h_mod.to(h.dtype).unsqueeze(1)
                        hook_cache[mid_layer] = h_new[:, -1, :].detach()
                        return (h_new,) + out[1:] if is_tup else h_new
                    hook_cache[mid_layer] = h[:, -1, :].detach()
                    return out
                hook_handles.append(dec_layers[mid_layer].register_forward_hook(_mid_fn))

            out = model(input_ids=enc["input_ids"], attention_mask=amask, position_ids=pids, use_cache=True, logits_to_keep=1)
            past_kv = get_cache_from_output(out)
            logits_last = out.logits[:, -1, :]
            del out, enc

            if method == "PID_Steering":
                pid_state["active"] = True

            if method == "Dynamic_Shortcut":
                h0 = hook_cache[mid_layer].float()
                ds_prev_h = F.normalize(h0, dim=-1)
                ds_h_sum = torch.zeros_like(h0)
                ds_ent_sum = torch.zeros(B0, dtype=torch.float32, device=device)
                ds_tok_cnt = torch.zeros(B0, dtype=torch.long, device=device)
                ds_n_steps = torch.zeros(B0, dtype=torch.long, device=device)
                ds_consec = torch.zeros(B0, dtype=torch.long, device=device)

            if method == "Soft_Thinking":
                in_answer_mode = [False] * B0

            gen_ids: List[List[int]] = [[] for _ in range(B0)]
            ans_open_pos: List[int] = [-1] * B0
            halt_tag = ["max_budget"] * B0
            active_orig = list(range(B0))
            cur_pos = pids[:, -1:] + 1
            del pids

            for step in range(budget):
                Ba = len(active_orig)
                if suppress_t is not None and suppress_t.numel() > 0:
                    logits_last = logits_last.index_fill(-1, suppress_t, float("-inf"))

                if method == "DoLa":
                    lf = logits_last.float()
                    probs_f = F.softmax(lf, dim=-1)
                    max_p, _ = probs_f.max(dim=-1, keepdim=True)
                    plausible = probs_f >= (0.10 * max_p)
                    best_jsd = torch.full((Ba,), -1.0, dtype=torch.float32, device=device)
                    chosen_mid = lf
                    h_dl_stack = torch.stack([hook_cache[dl] for dl in dola_layers], dim=0)
                    ml_stack = apply_logit_softcap_if_needed(model.lm_head(final_norm(h_dl_stack)), softcap)
                    for k_dl in range(ml_stack.shape[0]):
                        ml = ml_stack[k_dl].float()
                        if suppress_t is not None and suppress_t.numel() > 0:
                            ml = ml.index_fill(-1, suppress_t, float("-inf"))
                        d_val = topk_jsd(lf, ml, topk=32)
                        take = d_val > best_jsd
                        best_jsd = torch.where(take, d_val, best_jsd)
                        chosen_mid = torch.where(take.unsqueeze(-1), ml, chosen_mid)
                    del h_dl_stack, ml_stack
                    contrast = (F.log_softmax(lf, dim=-1) - F.log_softmax(chosen_mid, dim=-1)).masked_fill(~plausible, -1e9)
                    nt = torch.argmax(contrast, dim=-1)
                else:
                    nt = torch.argmax(logits_last, dim=-1)

                if method == "Dynamic_Shortcut":
                    pf_top, _ = torch.topk(F.softmax(logits_last.float(), dim=-1), k=16, dim=-1)
                    pf_top = (pf_top / pf_top.sum(dim=-1, keepdim=True)).clamp_min(1e-9)
                    ent_step = -(pf_top * pf_top.log()).sum(dim=-1)
                    ds_ent_sum = ds_ent_sum + ent_step
                    ds_h_sum = ds_h_sum + F.normalize(hook_cache[mid_layer].float(), dim=-1)
                    ds_tok_cnt = ds_tok_cnt + 1

                soft_embeds_next: Optional[torch.Tensor] = None
                soft_ple_next: Optional[torch.Tensor] = None
                if method == "Soft_Thinking":
                    assert embed_mod is not None
                    top_p, top_idx = torch.topk(F.softmax(logits_last.float(), dim=-1), k=8, dim=-1)
                    keep_p = top_p >= (0.05 * top_p[:, :1])
                    w_p = (top_p * keep_p.float())
                    w_p = (w_p / w_p.sum(dim=-1, keepdim=True).clamp_min(1e-9))
                    cand_e = embed_mod(top_idx)
                    cont_e = (w_p.to(cand_e.dtype).unsqueeze(-1) * cand_e).sum(dim=1, keepdim=True)
                    disc_e = embed_mod(nt).unsqueeze(1)
                    if has_ple:
                        cand_ple = compute_safe_ple(model, backbone, top_idx)
                        cont_ple = (w_p.to(cand_ple.dtype).view(Ba, 8, 1, 1) * cand_ple).sum(dim=1, keepdim=True)
                        disc_ple = compute_safe_ple(model, backbone, nt.unsqueeze(1))

                slot_done = [False] * Ba
                is_boundary = [False] * Ba
                nt_list = nt.tolist()

                for a_idx, orig_b in enumerate(active_orig):
                    tid = nt_list[a_idx]
                    if tid in eos_ids:
                        slot_done[a_idx] = True
                        halt_tag[orig_b] = "natural_eos"
                        continue
                    gen_ids[orig_b].append(tid)
                    if tid in newline_ids:
                        is_boundary[a_idx] = True

                    if method == "Soft_Thinking" and (not in_answer_mode[a_idx]) and len(gen_ids[orig_b]) % 4 == 0:
                        tail_s = tokenizer.decode(gen_ids[orig_b][-12:], skip_special_tokens=False).upper()
                        if "[ANSWER" in tail_s or "FINAL ANSWER" in tail_s:
                            in_answer_mode[a_idx] = True

                    if tid in newline_ids or (len(gen_ids[orig_b]) % 16 == 0) or tid == close_bracket_id:
                        hit_stop = check_stop_tag_window(gen_ids[orig_b], ans_open_pos, orig_b, tokenizer)
                        if hit_stop is not None:
                            slot_done[a_idx] = True
                            halt_tag[orig_b] = hit_stop
                            continue

                if method == "Dynamic_Shortcut" and any(is_boundary):
                    for a_idx, orig_b in enumerate(active_orig):
                        if (not is_boundary[a_idx]) or slot_done[a_idx]:
                            continue
                        cnt_b = int(ds_tok_cnt[a_idx].item())
                        if cnt_b < 4:
                            continue
                        ds_n_steps[a_idx] += 1
                        mean_h_b = F.normalize(ds_h_sum[a_idx] / float(cnt_b), dim=-1)
                        cos_b = float((mean_h_b * ds_prev_h[a_idx]).sum().item())
                        mean_ent_b = float((ds_ent_sum[a_idx] / float(cnt_b)).item())
                        if cos_b > 0.945 and mean_ent_b < 0.42:
                            ds_consec[a_idx] += 1
                        else:
                            ds_consec[a_idx] = 0
                        if (
                            int(ds_n_steps[a_idx].item()) >= 3
                            and len(gen_ids[orig_b]) >= 48
                            and int(ds_consec[a_idx].item()) >= 1
                            and cos_b > 0.955
                            and mean_ent_b < 0.38
                        ):
                            cur_txt = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                            if "[ANSWER]" not in cur_txt.upper():
                                slot_done[a_idx] = True
                                halt_tag[orig_b] = "shortcut_halt"
                        ds_prev_h[a_idx] = mean_h_b
                        ds_h_sum[a_idx].zero_()
                        ds_ent_sum[a_idx] = 0.0
                        ds_tok_cnt[a_idx] = 0

                if all(slot_done) or step == budget - 1:
                    break

                if method == "Soft_Thinking":
                    ans_m = torch.tensor(in_answer_mode, dtype=torch.bool, device=device).view(Ba, 1, 1)
                    soft_embeds_next = torch.where(ans_m, disc_e, cont_e)
                    if has_ple:
                        soft_ple_next = torch.where(ans_m.unsqueeze(-1), disc_ple, cont_ple)

                if any(slot_done):
                    keep_slots = [a for a in range(Ba) if not slot_done[a]]
                    keep_t = torch.tensor(keep_slots, dtype=torch.long, device=device)
                    past_kv = compact_kv_cache_rows(past_kv, keep_t)
                    amask = amask.index_select(0, keep_t)
                    cur_pos = cur_pos.index_select(0, keep_t)
                    nt = nt.index_select(0, keep_t)
                    active_orig = [active_orig[a] for a in keep_slots]
                    if method == "PID_Steering":
                        pid_state["I"] = pid_state["I"].index_select(0, keep_t)
                        pid_state["prev_err"] = pid_state["prev_err"].index_select(0, keep_t)
                    elif method == "Dynamic_Shortcut":
                        ds_prev_h = ds_prev_h.index_select(0, keep_t)
                        ds_h_sum = ds_h_sum.index_select(0, keep_t)
                        ds_ent_sum = ds_ent_sum.index_select(0, keep_t)
                        ds_tok_cnt = ds_tok_cnt.index_select(0, keep_t)
                        ds_n_steps = ds_n_steps.index_select(0, keep_t)
                        ds_consec = ds_consec.index_select(0, keep_t)
                    elif method == "Soft_Thinking":
                        in_answer_mode = [in_answer_mode[a] for a in keep_slots]
                        assert soft_embeds_next is not None
                        soft_embeds_next = soft_embeds_next.index_select(0, keep_t)
                        if soft_ple_next is not None:
                            soft_ple_next = soft_ple_next.index_select(0, keep_t)

                amask = torch.cat([amask, torch.ones((len(active_orig), 1), dtype=amask.dtype, device=device)], dim=1)
                if method == "Soft_Thinking":
                    st_kw: Dict[str, Any] = {}
                    if soft_ple_next is not None:
                        st_kw["per_layer_inputs"] = soft_ple_next
                    out = model(
                        inputs_embeds=soft_embeds_next,
                        attention_mask=amask,
                        position_ids=cur_pos,
                        past_key_values=past_kv,
                        use_cache=True,
                        **st_kw,
                    )
                else:
                    out = model(
                        input_ids=nt.unsqueeze(1),
                        attention_mask=amask,
                        position_ids=cur_pos,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                past_kv = get_cache_from_output(out)
                logits_last = out.logits[:, -1, :]
                cur_pos = cur_pos + 1
                del out
        except torch.cuda.OutOfMemoryError:
            for h in hook_handles:
                h.remove()
            hook_handles.clear()
            hook_cache.clear()
            gc.collect()
            safe_cuda_empty_cache(device)
            if B0 <= 1:
                raise
            mid_b = B0 // 2
            print(f"  [{method}] OOM on chunk B={B0}; auto-splitting into {mid_b} + {B0 - mid_b} (lossless).", flush=True)
            pending_chunks = [batch_it[:mid_b], batch_it[mid_b:]] + pending_chunks
            continue
        finally:
            for h in hook_handles:
                h.remove()
            hook_cache.clear()

        b_idx_chunk += 1
        del past_kv, amask, cur_pos, logits_last
        for b, it_b in enumerate(batch_it):
            u_b = it_b["uid"]
            draft_by_uid[u_b] = tokenizer.decode(gen_ids[b], skip_special_tokens=True)
            tok_cnt_by_uid[u_b] = len(gen_ids[b])
            halt_reason_by_uid[u_b] = halt_tag[b]

        ckpt_every = max(4, 960 // max(1, B0))
        if b_idx_chunk % ckpt_every == 0 or len(draft_by_uid) == len(items):
            safe_cuda_empty_cache(device)
            safe_cuda_sync(device)
            cur_tot_sec = accumulated_sec + (time.perf_counter() - t_seg_start)
            tmp_ckpt = ckpt_path + ".tmp"
            with open(tmp_ckpt, "w", encoding="utf-8") as f:
                json.dump({
                    "draft_by_uid": draft_by_uid,
                    "tok_cnt_by_uid": tok_cnt_by_uid,
                    "halt_reason_by_uid": halt_reason_by_uid,
                    "accumulated_sec": cur_tot_sec,
                }, f, ensure_ascii=False)
            os.replace(tmp_ckpt, ckpt_path)
            print(f"  [{method}] {len(draft_by_uid)}/{len(items)} generated ({cur_tot_sec:.1f}s)", flush=True)

    safe_cuda_sync(device)
    stage1_sec = accumulated_sec + (time.perf_counter() - t_seg_start)
    t_s2_start = time.perf_counter()

    cue_space = "\nFinal Answer: [ANSWER] "
    short_uids: List[str] = []
    short_prefixes: List[str] = []
    for it in items:
        u = it["uid"]
        raw_d = draft_by_uid[u]
        if needs_short_answer_finalization(it, raw_d, halt_reason_by_uid[u]):
            body_d = strip_answer_tag_from_draft(raw_d)
            r_p = build_prompt(tokenizer, it, method)
            short_uids.append(u)
            short_prefixes.append(r_p + (body_d + cue_space if body_d else "Final Answer: [ANSWER] "))

    if short_prefixes:
        dec_txts, dec_lens = decode_short_answer_batch(
            model=model,
            tokenizer=tokenizer,
            prefixes=short_prefixes,
            eos_ids=eos_ids,
            suppress_t=suppress_t,
            device=device,
            max_ans_tokens=16,
            batch_size=eff_bs,
        )
        for u, d_txt, d_len in zip(short_uids, dec_txts, dec_lens):
            tok_cnt_by_uid[u] += int(d_len)
            body_d = strip_answer_tag_from_draft(draft_by_uid[u])
            draft_by_uid[u] = f"{body_d}\nFinal Answer: [ANSWER] {d_txt}"

    records: List[Dict[str, Any]] = []
    for it in items:
        u = it["uid"]
        qt = it["qtype"]
        final_raw = draft_by_uid[u]
        ok, pred_s = grade_item(it, final_raw)
        gold_s = (
            ",".join(sorted(it["gold_letters"]))
            if qt == "mcq_single"
            else " | ".join(_get_clean_gold_aliases(it))
        )
        records.append({
            "uid": u,
            "benchmark": it["benchmark"],
            "qtype": qt,
            "method": method,
            "correct": bool(ok),
            "pred": pred_s,
            "gold": gold_s,
            "gen_tokens": int(tok_cnt_by_uid[u]),
            "probe_tokens": 0,
            "halt_reason": halt_reason_by_uid[u],
            "raw_output": final_raw,
        })

    safe_cuda_empty_cache(device)
    safe_cuda_sync(device)
    total_elapsed = stage1_sec + (time.perf_counter() - t_s2_start)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return records, total_elapsed


def summarize_method_comp_logiqa(
    items: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
    elapsed_sec: float,
    cot_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    n_tot = len(records)
    n_cor = sum(1 for r in records if r["correct"])
    avg_gen = sum(int(r["gen_tokens"]) for r in records) / max(1, n_tot)
    avg_prb = sum(int(r.get("probe_tokens", 0)) for r in records) / max(1, n_tot)
    early_cnt = sum(1 for r in records if str(r.get("halt_reason", "")).startswith(("early_halt", "shortcut_halt")))

    by_bench: Dict[str, Dict[str, Any]] = {}
    for bname in ("Compositional_Celebrities", "LogiQA"):
        sub = [r for r in records if r["benchmark"] == bname]
        if not sub:
            continue
        bc = sum(1 for r in sub if r["correct"])
        bt = len(sub)
        by_bench[bname] = {
            "correct": bc,
            "total": bt,
            "acc_pct": round(100.0 * bc / bt, 2),
            "avg_tokens": round(sum(int(r["gen_tokens"]) for r in sub) / bt, 1),
            "early_halt_count": sum(1 for r in sub if str(r.get("halt_reason", "")).startswith(("early_halt", "shortcut_halt"))),
        }

    macro_pct = sum(v["acc_pct"] for v in by_bench.values()) / max(1, len(by_bench))
    vs_cot = {"rescued": 0, "broken": 0, "net_gain_items": 0}
    if cot_map is not None:
        resc = sum(1 for r in records if r["correct"] and (not cot_map.get(r["uid"], {}).get("correct", False)))
        brok = sum(1 for r in records if (not r["correct"]) and cot_map.get(r["uid"], {}).get("correct", False))
        vs_cot = {"rescued": resc, "broken": brok, "net_gain_items": resc - brok}

    return {
        "overall_correct": n_cor,
        "overall_total": n_tot,
        "micro_acc_pct": round(100.0 * n_cor / max(1, n_tot), 2),
        "macro_acc_2bench_pct": round(macro_pct, 2),
        "avg_gen_tokens": round(avg_gen, 1),
        "avg_probe_tokens": round(avg_prb, 1),
        "avg_total_tokens_incl_probes": round(avg_gen + avg_prb, 1),
        "total_wall_sec": round(elapsed_sec, 1),
        "early_halt_count": early_cnt,
        "vs_CoT": vs_cot,
        "by_benchmark": by_bench,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ACL 2027 Official Compositional Celebrities + LogiQA Baseline Suite")
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--hf_cache", type=str, default=os.environ.get("HF_HUB_CACHE", "./hf_cache"))
    parser.add_argument("--data_dir", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit_per_bench", type=int, default=0)
    parser.add_argument("--dtype_mode", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--methods", type=str, default=",".join(DEFAULT_8_BASELINES))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    items, calib_items = load_comp_logiqa_manifest(args.data_dir)

    if args.limit_per_bench > 0:
        sliced: List[Dict[str, Any]] = []
        cnt: Dict[str, int] = {}
        for it in items:
            b = it["benchmark"]
            if cnt.get(b, 0) < args.limit_per_bench:
                sliced.append(it)
                cnt[b] = cnt.get(b, 0) + 1
        items = sliced

    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    use_cuda = (cuda_env is None or cuda_env.strip() not in ("-1", "")) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if device.type != "cuda":
        dtype = torch.bfloat16 if args.dtype_mode == "bf16" else torch.float32
    elif args.dtype_mode == "fp32":
        dtype = torch.float32
    elif args.dtype_mode == "bf16" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif args.dtype_mode == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print(f"[COMP-LOGIQA] Loading frozen {args.model_id} ({dtype}) on {device} | items={len(items)} | bs={args.batch_size}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=args.hf_cache)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = load_frozen_language_model(args.model_id, dtype, args.hf_cache, device)
    newline_ids = get_true_newline_token_ids(tokenizer)
    eos_ids, suppress_ids = get_model_eos_and_suppress_ids(model, tokenizer)
    preflight_info = run_preflight_checks(model, tokenizer, device)
    n_layers = get_num_layers(model)
    softcap = get_final_logit_softcap(model)
    print(
        f"[COMP-LOGIQA] Layers={n_layers} | softcap={softcap} | eos_ids={sorted(eos_ids)} | suppress_cnt={len(suppress_ids)}",
        flush=True,
    )

    target_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in target_methods:
        if m not in SUPPORTED_BASELINES:
            raise ValueError(f"Method {m!r} not in external baselines {sorted(SUPPORTED_BASELINES)}")

    summary_path = os.path.join(args.out_dir, "summary_comp_logiqa.json")
    summary_by_method: Dict[str, Any] = {}
    if os.path.exists(summary_path):
        summary_by_method = json.load(open(summary_path, "r", encoding="utf-8")).get("methods", {})

    cot_map: Optional[Dict[str, Dict[str, Any]]] = None
    cot_pred_file = os.path.join(args.out_dir, "preds_CoT.jsonl")
    if os.path.exists(cot_pred_file):
        cot_loaded = [json.loads(ln) for ln in open(cot_pred_file, "r", encoding="utf-8") if ln.strip()]
        if len(cot_loaded) == len(items):
            cot_map = {r["uid"]: r for r in cot_loaded}

    for mname in target_methods:
        pred_path = os.path.join(args.out_dir, f"preds_{mname}.jsonl")
        time_path = os.path.join(args.out_dir, f"time_{mname}.json")
        ckpt_path = os.path.join(args.out_dir, f"ckpt_stage1_{mname}.json")

        if os.path.exists(pred_path) and os.path.exists(time_path):
            loaded = [json.loads(ln) for ln in open(pred_path, "r", encoding="utf-8") if ln.strip()]
            if len(loaded) == len(items):
                elap = float(json.load(open(time_path, "r", encoding="utf-8"))["elapsed_sec"])
                print(f"[SKIP-COMPLETED] {mname} ({len(loaded)} items, {elap:.1f}s)", flush=True)
                if mname == "CoT":
                    cot_map = {r["uid"]: r for r in loaded}
                summary_by_method[mname] = summarize_method_comp_logiqa(items, loaded, elap, cot_map)
                continue

        print(f"\n================ RUNNING {mname} (N={len(items)}, bs={args.batch_size}) ================", flush=True)
        recs, elap = run_external_baseline(
            method=mname,
            items=items,
            calib_items=calib_items,
            model=model,
            tokenizer=tokenizer,
            newline_ids=newline_ids,
            eos_ids=eos_ids,
            suppress_ids=suppress_ids,
            device=device,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            ckpt_path=ckpt_path,
        )

        uid_order = {it["uid"]: i for i, it in enumerate(items)}
        recs.sort(key=lambda r: uid_order[r["uid"]])

        host_pid = f"{socket.gethostname()}.{os.getpid()}"
        tmp_pred = f"{pred_path}.{host_pid}.tmp"
        with open(tmp_pred, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp_pred, pred_path)

        tmp_time = f"{time_path}.{host_pid}.tmp"
        with open(tmp_time, "w", encoding="utf-8") as f:
            json.dump({"method": mname, "elapsed_sec": elap}, f)
        os.replace(tmp_time, time_path)

        if mname == "CoT":
            cot_map = {r["uid"]: r for r in recs}
        elif cot_map is None and os.path.exists(cot_pred_file):
            cot_loaded = [json.loads(ln) for ln in open(cot_pred_file, "r", encoding="utf-8") if ln.strip()]
            if len(cot_loaded) == len(items):
                cot_map = {r["uid"]: r for r in cot_loaded}

        msum = summarize_method_comp_logiqa(items, recs, elap, cot_map)
        if os.path.exists(summary_path):
            try:
                latest_methods = json.load(open(summary_path, "r", encoding="utf-8")).get("methods", {})
                summary_by_method.update(latest_methods)
            except Exception:
                pass
        summary_by_method[mname] = msum
        bb = msum["by_benchmark"]
        cc_s = f"{bb['Compositional_Celebrities']['acc_pct']:5.2f}%({bb['Compositional_Celebrities']['avg_tokens']:5.1f}t)" if "Compositional_Celebrities" in bb else "N/A"
        lq_s = f"{bb['LogiQA']['acc_pct']:5.2f}%({bb['LogiQA']['avg_tokens']:5.1f}t)" if "LogiQA" in bb else "N/A"
        print(
            f"[DONE] {mname:18s} | Micro={msum['micro_acc_pct']:5.2f}% | Macro={msum['macro_acc_2bench_pct']:5.2f}% | "
            f"CompCeleb={cc_s} | LogiQA={lq_s} | Tok={msum['avg_gen_tokens']:5.1f} | Time={msum['total_wall_sec']:6.1f}s",
            flush=True,
        )

        tmp_sum = f"{summary_path}.{host_pid}.tmp"
        with open(tmp_sum, "w", encoding="utf-8") as f:
            json.dump({
                "model_id": args.model_id,
                "dtype": str(dtype),
                "total_items": len(items),
                "preflight": preflight_info,
                "methods": summary_by_method,
            }, f, ensure_ascii=False, indent=2)
        os.replace(tmp_sum, summary_path)

    print("\n=== TARGET EXTERNAL BASELINES EXECUTION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
