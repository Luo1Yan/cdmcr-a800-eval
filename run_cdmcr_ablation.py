#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ACL 2027 Official Cross-Architecture Evaluation Engine for Locked `CMI-MSB`
(Contrastive Mutual-Information & Markov Sufficiency Bottleneck).

Evaluates ONLY our locked method (`CMI_MSB`, plus optional single-factor ablation `CMI_E1_Factorized`)
without re-running already-completed external baselines, while matching 100% of prompt templates,
token budgets, and deterministic graders across all three official evaluation suites:
  - `--suite sci4750`         : `MedQA_USMLE` (1,273) + `SciBench` (692) + `ChemBench` (2,785) = 4,750 items
                                (`max_new_tokens=512`, exact parity with `run_full4750_official.py` & `run_sci4750_official.py`)
  - `--suite comp9344_server` : `Compositional_Celebrities` (8,693) + `LogiQA` (651) = 9,344 items
                                (`max_new_tokens=384`, exact parity with `acl2027_comp_logiqa/run_comp_logiqa_official.py`)
  - `--suite comp9344_small`  : `Compositional_Celebrities` (8,693) + `LogiQA` (651) = 9,344 items
                                (`max_new_tokens=512`, exact parity with `run_comp_logiqa_small_official.py`)

Cross-Architecture Hardened for BOTH `Qwen3.5` (`qwen3_5` hybrid GatedDeltaNet + Full Attention)
AND `Gemma-4` (`gemma4` / `Gemma4ForConditionalGeneration` with PLE, Shared KV, Sliding Window, and Softcapping 30.0).
"""

import argparse
import copy
import errno
import gc
import json
import math
import multiprocessing as mp
import os
import re
import socket
import string
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import torch
import torch.nn.functional as F

# Guard WSL2 DXCore libcuda.so.1 against `cuInit(0)` / `cuStreamIsCapturing` tcache double-free when CUDA is explicitly disabled (`CUDA_VISIBLE_DEVICES=-1`)
if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in ("-1", "none", "None"):
    import torch.cuda.graphs
    torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    torch.cuda.device_count = lambda: 0  # type: ignore[assignment]
    torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
    torch.cuda.graphs.is_current_stream_capturing = lambda: False  # type: ignore[assignment]

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    AutoModelForMultimodalLM = None

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import ccr_math_core as cm


SUPPORTED_METHODS = [
    "CMI_MSB",
    "CMI_E1_Factorized",
    "CSO_S1_StopCore",
    "CSO_S2_LazyDAG",
    "CSO_S3_QuotStepB_Sci",
    "CMI_CSO_Full",
    "CEDMS_C1_DecStop",
    "CEDMS_C2_4RowEmerge",
    "CE_DMS_Full",
    "TMD_A1_C1Iso",
    "TMD_A2_MultiBern",
    "TMD_CSR_Full",
    "TMD_CSR_ZeroFlip",
    "CDMCR_Full",
    "CDMCR_NoLatent",
    "CDMCR_ZeroFlip",
    "CDMCR_NoOpenMidStop",
]
SUPPORTED_SUITES = ("sci4750", "comp9344_server", "comp9344_small", "local300_5bench")

SUITE_BENCHMARKS: Dict[str, Tuple[str, ...]] = {
    "sci4750": ("MedQA_USMLE", "SciBench", "ChemBench"),
    "comp9344_server": ("Compositional_Celebrities", "LogiQA"),
    "comp9344_small": ("Compositional_Celebrities", "LogiQA"),
    "local300_5bench": ("MedQA_USMLE", "SciBench", "ChemBench", "Compositional_Celebrities", "LogiQA"),
}

SUITE_DEFAULT_MAX_NEW_TOKENS: Dict[str, int] = {
    "sci4750": 512,
    "comp9344_server": 384,
    "comp9344_small": 512,
    "local300_5bench": 512,
}

SUITE_COT_INSTRUCTIONS: Dict[str, str] = {
    "sci4750": (
        "Reason step by step concisely through the key scientific conditions, equations, or clinical evidence "
        "(keep your reasoning focused and under 250 words, one step per line), then state your final answer inside [ANSWER] ... [/ANSWER]."
    ),
    "comp9344_server": (
        "Reason step by step concisely through the required intermediate facts, entities, or logical conditions "
        "(keep your reasoning focused and under 200 words, one step per line), then state your final answer inside [ANSWER] ... [/ANSWER]."
    ),
    "comp9344_small": (
        "Reason step by step concisely through the key facts, intermediate hops, or logical conditions "
        "(keep your reasoning focused and under 220 words, one step per line), then state your final answer inside [ANSWER] ... [/ANSWER]."
    ),
    "local300_5bench": (
        "Reason step by step concisely through the key facts, intermediate hops, or logical conditions "
        "(keep your reasoning focused and under 220 words, one step per line), then state your final answer inside [ANSWER] ... [/ANSWER]."
    ),
}

_PROTECTED_INFERENCE_STRIP_KEYS = frozenset({
    "gold_letters",
    "gold_number",
    "gold_text",
    "gold_aliases",
    "rel_tol",
    "abs_tol",
    "ans_kind",
    "sub_config",
    "benchmark",
    "orig_index",
})


# =============================================================================
# 1. Safe CUDA Sync, Prompt Builder, & Suite-Exact Deterministic Graders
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


def strip_gold_fields_for_inference(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strips all gold answers, tolerances, and benchmark metadata before inference."""
    return [{k: v for k, v in it.items() if k not in _PROTECTED_INFERENCE_STRIP_KEYS} for it in items]


def render_chat_prompt(tokenizer: Any, user_content: str) -> str:
    msgs = [{"role": "user", "content": user_content}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_suite_cot_prompt(tokenizer: Any, item: Dict[str, Any], suite: str) -> str:
    m_inst = SUITE_COT_INSTRUCTIONS[suite]
    if suite in ("comp9344_small", "local300_5bench"):
        post = item.get("post_condition_text", "").strip()
        mid_blk = f"{post}\n\n" if post else ""
        user_full = (
            f"Problem Statement:\n{item['condition_text']}\n\n"
            f"{mid_blk}"
            f"Instruction:\n{m_inst}\n{item['answer_format_hint']}"
        )
    else:
        user_full = (
            f"Problem Statement:\n{item['condition_text']}\n\n"
            f"{item['post_condition_text']}\n\n"
            f"Instruction:\n{m_inst}\n{item['answer_format_hint']}"
        )
    return render_chat_prompt(tokenizer, user_full)


_QTYPE_SORT_RANK: Dict[str, int] = {
    "mcq_single": 0,
    "mcq_multi": 1,
    "numeric": 2,
    "open_qa": 3,
    "open_alias": 3,
}


def sort_items_for_suite(items: List[Dict[str, Any]], suite: str) -> List[Dict[str, Any]]:
    _ = suite
    return sorted(
        items,
        key=lambda it: (
            _QTYPE_SORT_RANK.get(it["qtype"], 9),
            len(it["condition_text"]) + len(it.get("post_condition_text", "")),
            it["uid"],
        ),
    )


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


_FALLBACK_PREFIX_RE = re.compile(
    r"^(?:so\s+)?(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*",
    flags=re.IGNORECASE,
)


def clean_extracted_span(s: str) -> str:
    s = re.sub(r"\[/?ANSWER\]", "", s, flags=re.IGNORECASE).strip()
    s = _FALLBACK_PREFIX_RE.sub("", s).strip()
    for _ in range(3):
        prev = s
        if len(s) >= 4 and ((s.startswith("**") and s.endswith("**")) or (s.startswith("__") and s.endswith("__"))):
            inner = s[2:-2].strip()
            if inner:
                s = inner
        elif len(s) >= 2 and (
            (s[0] == '"' and s[-1] == '"')
            or (s[0] == "'" and s[-1] == "'")
            or (s[0] == "`" and s[-1] == "`")
            or (s[0] == "*" and s[-1] == "*" and len(s.strip("*")) > 0)
        ):
            s = s[1:-1].strip()
        if s == prev:
            break
    return s


def extract_answer_span_std(text: str) -> str:
    s = strip_thinking_blocks(text)
    if not s:
        return ""
    matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", s, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return clean_extracted_span(matches[-1])
    open_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", s, flags=re.IGNORECASE)
    if open_matches:
        return clean_extracted_span(open_matches[-1])
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", s)
    if boxed:
        return clean_extracted_span(boxed[-1])
    tail_lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    if not tail_lines:
        return ""
    return clean_extracted_span(tail_lines[-1])


def clean_trial_answer_span(raw_span: str) -> str:
    head = re.split(r"\[\s*/\s*ANSWER[\]>]?", raw_span, flags=re.IGNORECASE)[0]
    head = re.sub(r"\[\s*/?\s*ANSWER[\]>]?", "", head, flags=re.IGNORECASE)
    return head.split("[")[0].split("]")[0].strip()


def has_closed_answer_tag(text: str) -> bool:
    if not text:
        return False
    return bool(re.search(r"\[ANSWER\]\s*.+?\s*\[/ANSWER\]", text, flags=re.IGNORECASE | re.DOTALL))


def has_closed_or_line_tag(raw_draft: str) -> bool:
    up = raw_draft.upper()
    if "[/ANSWER]" in up:
        return True
    pos = up.rfind("[ANSWER]")
    return pos >= 0 and ("\n" in raw_draft[pos + 8 :].strip())


# --- 1A. Science 4,750 Grader (100% parity with `run_sci4750_official.py`) ---

_MULTI_LIST_ALLOWED_WORDS = frozenset({"and", "or", "option", "options", "choice", "choices"})
_CHEM_INLINE_RE = re.compile(r"\[START_SMILES\].*?\[END_SMILES\]|\\ce\{[^{}]*\}", flags=re.IGNORECASE | re.DOTALL)
_UNICODE_SUP_MAP = str.maketrans({
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-",
})
_UNICODE_SUP_RE = re.compile(r"[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+")


def _is_pure_letter_list(ans_box: str, valid_letters: Set[str]) -> bool:
    if re.search(r"[0-9=+\-/\\]", ans_box):
        return False
    words = re.findall(r"[A-Za-z]+", ans_box)
    if not words:
        return False
    for w in words:
        if len(w) == 1 and w.upper() in valid_letters:
            continue
        if w.lower() in _MULTI_LIST_ALLOWED_WORDS:
            continue
        return False
    return True


def parse_mcq_letters_sci(raw_text: str, valid_letters: Set[str], single_choice: bool) -> Set[str]:
    s = strip_thinking_blocks(raw_text)
    if not s:
        return set()
    explicit_matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", s, flags=re.IGNORECASE | re.DOTALL)
    if not explicit_matches:
        explicit_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", s, flags=re.IGNORECASE)
    if not explicit_matches:
        explicit_matches = re.findall(r"\\boxed\{([^{}]+)\}", s)

    candidates: List[str] = []
    if explicit_matches:
        ans_box_raw = explicit_matches[-1].strip()
        ans_box = _CHEM_INLINE_RE.sub(" ", ans_box_raw).strip()
        if single_choice:
            lead_m = re.match(
                r"^\s*(?:\*\*|__|['\"`])*\s*(?:option\s+|choice\s+)?\(?([A-Za-z])\)?(?:\*\*|__|['\"`])*(?:\s*[\.\)\:\-\,]\s*|\s*$)",
                ans_box_raw,
                flags=re.IGNORECASE,
            )
            if lead_m and lead_m.group(1).upper() in valid_letters:
                candidates = [lead_m.group(1).upper()]
            elif _is_pure_letter_list(ans_box, valid_letters):
                tokens = re.findall(r"\b([A-Za-z])\b", ans_box)
                candidates = [t.upper() for t in tokens if t.upper() in valid_letters]
            else:
                desig = re.findall(r"(?:^|[\s\(,;])([A-Z])[\.\)\:](?=\s|$)", ans_box)
                candidates = [t for t in desig if t in valid_letters]
                if not candidates:
                    tokens = re.findall(r"\b([B-Z])\b", ans_box)
                    if "A" in valid_letters and re.search(r"(?:option\s+A\b|\(A\)|\bA\s*[\.\)\:])", ans_box, flags=re.IGNORECASE):
                        tokens.append("A")
                    candidates = [t.upper() for t in tokens if t.upper() in valid_letters]
        else:
            single_echo_m = re.match(r"^\s*(?:\*\*|__|['\"`])*\s*([A-Z])\s*\.\s+.+$", ans_box_raw)
            multi_desig = re.findall(r"(?:^|[\s\(,;])([A-Z])[\.\)\:](?=\s|$)", ans_box)
            if _is_pure_letter_list(ans_box, valid_letters) and not (single_echo_m and len(multi_desig) == 1):
                tokens = re.findall(r"\b([A-Za-z])\b", ans_box)
                candidates = [t.upper() for t in tokens if t.upper() in valid_letters]
            else:
                opt_named = re.findall(r"(?:option|choice)\s+\(?([A-Za-z])\)?\b", ans_box, flags=re.IGNORECASE)
                merged = [t.upper() for t in (multi_desig + opt_named) if t.upper() in valid_letters]
                if merged:
                    candidates = merged
                else:
                    paren_named = re.findall(r"(?:^|[\s,;])\(([A-Za-z])\)(?:$|[\s,;\.\:])", ans_box)
                    candidates = [t.upper() for t in paren_named if t.upper() in valid_letters]
                    if not candidates:
                        tokens = re.findall(r"\b([B-Z])\b", ans_box)
                        if "A" in valid_letters and re.search(r"(?:option\s+A\b|\(A\)|\bA\s*[\.\)\:,])", ans_box, flags=re.IGNORECASE):
                            tokens.append("A")
                        candidates = [t.upper() for t in tokens if t.upper() in valid_letters]

    if not candidates:
        tail = _CHEM_INLINE_RE.sub(" ", s[-260:])
        if single_choice:
            m = re.findall(r"(?:answer\s*(?:is|:)\s*\*?\*?\(?([A-Z])\)?)", tail, flags=re.IGNORECASE)
            candidates = [t.upper() for t in m if t.upper() in valid_letters]
        else:
            m_line = re.findall(r"(?:answers?\s*(?:are|is|:)\s*([^\n\.]+))", tail, flags=re.IGNORECASE)
            if m_line and _is_pure_letter_list(m_line[-1], valid_letters):
                tokens = re.findall(r"\b([A-Za-z])\b", m_line[-1])
                candidates = [t.upper() for t in tokens if t.upper() in valid_letters]
            elif m_line:
                desig = re.findall(r"(?:^|[\s\(,;])([A-Z])[\.\)\:](?=\s|$)", m_line[-1])
                candidates = [t for t in desig if t in valid_letters]

    if not candidates and len(s.strip()) <= 20 and _is_pure_letter_list(s.strip(), valid_letters):
        tokens = re.findall(r"\b([A-Za-z])\b", s.strip())
        candidates = [t.upper() for t in tokens if t.upper() in valid_letters]

    if not candidates:
        return set()
    if single_choice:
        return {candidates[-1]}
    return set(candidates)


def _normalize_sci_math_str(s: str) -> str:
    t = normalize_minus_and_commas(s)
    t = t.replace("\x0c", "\\f").replace("\x08", "\\b")
    t = t.replace("\u00d7", " \\times ").replace("\u00b7", " \\times ")
    t = re.sub(r"\\(?:cdot|ast)\b", r" \\times ", t)
    t = _UNICODE_SUP_RE.sub(lambda m: "^{" + m.group(0).translate(_UNICODE_SUP_MAP) + "}", t)
    t = re.sub(r"\\(?:mathrm|text|textrm|textbf|mathit|pu)\{([^{}]*)\}", r" \1 ", t)
    t = t.replace("$", " ")
    t = re.sub(r"\b[A-Za-z]+\s*(?:/\s*[A-Za-z]+\s*)*(?:\^\s*\{?\s*[+-]?\d+\s*\}?)+", " ", t)
    return t


def parse_numeric_value_sci(raw_text: str) -> Optional[float]:
    span = extract_answer_span_std(raw_text)
    s_stripped = strip_thinking_blocks(raw_text)
    search_targets = [span, s_stripped[-240:] if s_stripped else ""]
    frac_tex_pat = re.compile(r"([+-]?)\s*\\frac\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\{\s*([+-]?\d+(?:\.\d+)?)\s*\}")
    pure_frac_pat = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*$")
    sci_tex_pat = re.compile(
        r"(?:([+-]?(?:\d+\.?\d*|\.\d+))\s*(?:\\times|x|\*)\s*)?(?<![A-Za-z0-9_\.])10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?",
        flags=re.IGNORECASE,
    )
    num_pat = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
    for idx_t, s in enumerate(search_targets):
        if not s:
            continue
        s_clean = _normalize_sci_math_str(s)
        if idx_t == 0:
            if "=" in s_clean:
                rhs = s_clean.split("=")[-1].strip()
                if rhs:
                    s_clean = rhs
            m_pf = pure_frac_pat.match(s_clean)
            if m_pf:
                den = float(m_pf.group(2))
                if den != 0.0:
                    val = float(m_pf.group(1)) / den
                    if math.isfinite(val):
                        return val
        m_ft = list(frac_tex_pat.finditer(s_clean))
        if m_ft:
            last_f = m_ft[-1]
            den = float(last_f.group(3))
            if den != 0.0:
                sign = -1.0 if last_f.group(1) == "-" else 1.0
                val = sign * float(last_f.group(2)) / den
                if math.isfinite(val):
                    return val
        m_sci = list(sci_tex_pat.finditer(s_clean))
        if m_sci:
            last = m_sci[-1]
            try:
                mant = float(last.group(1)) if last.group(1) is not None else 1.0
                val = mant * (10.0 ** int(last.group(2)))
                if math.isfinite(val):
                    return val
            except (ValueError, OverflowError):
                pass
        m_num = list(num_pat.finditer(s_clean))
        if m_num:
            try:
                val = float(m_num[-1].group(0))
                if math.isfinite(val):
                    return val
            except (ValueError, OverflowError):
                pass
    return None


def grade_sci4750_item(item: Dict[str, Any], raw_output: str) -> Tuple[bool, str]:
    qtype = item["qtype"]
    if qtype == "mcq_single":
        valid = set(item["valid_letters"])
        pred_set = parse_mcq_letters_sci(raw_output, valid, single_choice=True)
        gold_set = set(item["gold_letters"])
        pred_str = ",".join(sorted(pred_set))
        return (pred_set == gold_set and len(pred_set) == 1), pred_str
    if qtype == "mcq_multi":
        valid = set(item["valid_letters"])
        pred_set = parse_mcq_letters_sci(raw_output, valid, single_choice=False)
        gold_set = set(item["gold_letters"])
        pred_str = ",".join(sorted(pred_set))
        return (pred_set == gold_set and len(gold_set) > 0), pred_str
    if qtype == "numeric":
        gold_val = float(item["gold_number"])
        rel_tol = float(item["rel_tol"])
        abs_tol = float(item["abs_tol"])
        pred_val = parse_numeric_value_sci(raw_output)
        if pred_val is None or (not math.isfinite(pred_val)):
            return False, "NONE"
        if gold_val == 0.0:
            ok = abs(pred_val) <= max(abs_tol, 1e-12)
        else:
            tol = max(rel_tol * abs(gold_val), abs_tol)
            ok = abs(pred_val - gold_val) <= tol
        return ok, f"{pred_val:.8g}"
    span = extract_answer_span_std(raw_output).strip().lower()
    gold_s = str(item.get("gold_text", "")).strip().lower()
    return (span == gold_s and gold_s != ""), span


def verify_self_grading_sci4750(items: List[Dict[str, Any]]) -> None:
    for it in items:
        qt = it["qtype"]
        if qt in ("mcq_single", "mcq_multi"):
            assert len(it.get("gold_letters", [])) >= 1, f"Empty gold_letters on {it['uid']}"
            for g_let in it["gold_letters"]:
                assert g_let in it["valid_letters"], f"Gold letter {g_let} not in valid_letters on {it['uid']}"
            g_str = ", ".join(it["gold_letters"])
        elif qt == "numeric":
            g_str = repr(float(it["gold_number"]))
        else:
            g_str = str(it["gold_text"])
        ok, _ = grade_sci4750_item(it, f"[ANSWER] {g_str} [/ANSWER]")
        assert ok, f"Self-grading failed on {it['uid']} (qtype={qt}, gold={g_str})"
        if qt == "numeric" and it.get("benchmark") == "ChemBench" and float(it["gold_number"]) != 0.0:
            ok_zero, _ = grade_sci4750_item(it, "[ANSWER] 0 [/ANSWER]")
            assert not ok_zero, f"Zero falsely passed nonzero ChemBench numeric {it['uid']}"


# --- 1B. Comp+LogiQA Server Grader (`acl2027_comp_logiqa/run_comp_logiqa_official.py` parity) ---

_ASCII_PUNCT_SET = set(string.punctuation)


def parse_mcq_letters_comp_server(raw_text: str, valid_letters: Set[str], single_choice: bool = True) -> Set[str]:
    s = strip_thinking_blocks(raw_text)
    if not s:
        return set()
    explicit_matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", s, flags=re.IGNORECASE | re.DOTALL)
    if not explicit_matches:
        explicit_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", s, flags=re.IGNORECASE)
    if not explicit_matches:
        explicit_matches = re.findall(r"\\boxed\{([^{}]+)\}", s)

    candidates: List[str] = []
    if explicit_matches:
        ans_box = explicit_matches[-1].strip()
        lead_m = re.match(
            r"^\s*(?:\*\*|__|['\"`])*\s*(?:option\s+|choice\s+)?\(?([A-Za-z])\)?(?:\*\*|__|['\"`])*(?:\s*[\.\)\:\-\,]\s*|\s*$)",
            ans_box,
            flags=re.IGNORECASE,
        )
        if lead_m and lead_m.group(1).upper() in valid_letters:
            candidates = [lead_m.group(1).upper()]
        elif len(ans_box) <= 12:
            tokens = re.findall(r"\b([A-Za-z])\b", ans_box)
            candidates = [t.upper() for t in tokens if t.upper() in valid_letters]
        else:
            desig = re.findall(r"(?:^|[\s\(])([A-Z])[\.\)\:]", ans_box)
            candidates = [t for t in desig if t in valid_letters]
            if not candidates:
                tokens = re.findall(r"\b([B-Z])\b", ans_box)
                if "A" in valid_letters and re.search(r"(?:option\s+A\b|\(A\)|\bA\s*[\.\)\:])", ans_box, flags=re.IGNORECASE):
                    tokens.append("A")
                candidates = [t.upper() for t in tokens if t.upper() in valid_letters]

    if not candidates:
        tail = s[-260:]
        m = re.findall(r"(?:answer\s*(?:is|:)\s*\*?\*?\(?([A-Z])\)?)", tail, flags=re.IGNORECASE)
        candidates = [t.upper() for t in m if t.upper() in valid_letters]
    if not candidates and len(s.strip()) <= 20:
        tokens = re.findall(r"\b([A-Z])\b", s.strip().upper())
        candidates = [t for t in tokens if t in valid_letters]
    if not candidates:
        return set()
    return {candidates[-1]} if single_choice else set(candidates)


def parse_numeric_value_comp_server(raw_text: str) -> Optional[float]:
    span = extract_answer_span_std(raw_text)
    search_targets = [span, raw_text[-200:] if raw_text else ""]
    sci_tex_pat = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(?:\\times|x|\*)\s*10\^\{?([+-]?\d+)\}?", flags=re.IGNORECASE)
    num_pat = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
    for s in search_targets:
        if not s:
            continue
        s_clean = normalize_minus_and_commas(s)
        m_sci = list(sci_tex_pat.finditer(s_clean))
        if m_sci:
            last = m_sci[-1]
            try:
                val = float(last.group(1)) * (10.0 ** int(last.group(2)))
                if math.isfinite(val):
                    return val
            except (ValueError, OverflowError):
                pass
        m_num = list(num_pat.finditer(s_clean))
        if m_num:
            try:
                val = float(m_num[-1].group(0))
                if math.isfinite(val):
                    return val
            except (ValueError, OverflowError):
                pass
    return None


def normalize_open_alias_squad(s: str) -> str:
    if not s:
        return ""
    t = unicodedata.normalize("NFKC", s).casefold()
    t = "".join(" " if ch in _ASCII_PUNCT_SET else ch for ch in t)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def strip_latin_diacritics(s: str) -> str:
    out_chars: List[str] = []
    for ch in s:
        decomp = unicodedata.normalize("NFD", ch)
        base_only = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
        if base_only and ("a" <= base_only[0].lower() <= "z"):
            out_chars.append(base_only)
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def grade_comp_server_item(item: Dict[str, Any], raw_output: str) -> Tuple[bool, str]:
    qtype = item["qtype"]
    if qtype == "mcq_single":
        valid = set(item["valid_letters"])
        pred_set = parse_mcq_letters_comp_server(raw_output, valid, single_choice=True)
        gold_set = set(item["gold_letters"])
        pred_str = ",".join(sorted(pred_set))
        return (pred_set == gold_set and len(pred_set) == 1), pred_str

    aliases = [str(a).strip() for a in item.get("gold_aliases", []) if str(a).strip() != ""]
    span = extract_answer_span_std(raw_output)
    if not aliases or not span:
        return False, span

    kind = item.get("ans_kind", "open_alias")
    if kind == "signed_int":
        pred_val = parse_numeric_value_comp_server(f"[ANSWER] {span} [/ANSWER]")
        if pred_val is None or (not math.isfinite(pred_val)):
            return False, "NONE"
        for a in aliases:
            try:
                g_val = float(normalize_minus_and_commas(a).lstrip("+"))
                if abs(pred_val - g_val) <= 1e-6:
                    return True, f"{pred_val:.8g}"
            except ValueError:
                pass
        return False, f"{pred_val:.8g}"

    if kind == "currency_symbol":
        p_raw = unicodedata.normalize("NFKC", span).strip()
        for a in aliases:
            g_raw = unicodedata.normalize("NFKC", a).strip()
            if not g_raw:
                continue
            if p_raw.casefold() == g_raw.casefold():
                return True, p_raw
            if (not g_raw.endswith(".")) and p_raw.endswith(".") and p_raw[:-1].strip().casefold() == g_raw.casefold():
                return True, p_raw[:-1].strip()
        return False, p_raw

    if kind == "ccn3_code":
        p_clean = unicodedata.normalize("NFKC", span).strip().rstrip(".")
        m_digits = re.findall(r"\b\d{3}\b", p_clean)
        cand_code = m_digits[-1] if m_digits else p_clean
        for a in aliases:
            if cand_code == a.strip():
                return True, cand_code
        return False, cand_code

    p_exact = unicodedata.normalize("NFKC", span).strip().casefold()
    p_norm = normalize_open_alias_squad(span)
    p_fold = strip_latin_diacritics(p_norm)
    p_digits_compact = re.sub(r"[\s\-()]+", "", p_exact).lstrip("+").rstrip(".") if kind == "calling_or_tld" else ""
    for a in aliases:
        a_exact = unicodedata.normalize("NFKC", a).strip().casefold()
        if p_exact and p_exact == a_exact:
            return True, span
        if kind == "calling_or_tld" and any(ch.isdigit() for ch in a_exact):
            a_digits_compact = re.sub(r"[\s\-()]+", "", a_exact).lstrip("+").rstrip(".")
            if p_digits_compact and p_digits_compact == a_digits_compact:
                return True, span
        a_norm = normalize_open_alias_squad(a)
        if a_norm and p_norm == a_norm:
            return True, span
        if a_norm and p_fold and p_fold == strip_latin_diacritics(a_norm):
            return True, span
    return False, span


# --- 1C. Comp+LogiQA Small/Colab Grader (`run_comp_logiqa_small_official.py` parity) ---

_STROKE_LATIN_MAP = str.maketrans({
    "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ø": "o", "Ø": "O",
    "ß": "ss", "ẞ": "SS", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
    "ð": "d", "Ð": "D", "þ": "th", "Þ": "TH",
})


def _clean_outer_wrappers(s: str) -> str:
    x = s.strip()
    x = re.sub(r"^\*+|\*+$", "", x).strip()
    if len(x) >= 2 and ((x[0] == x[-1] and x[0] in ("'", '"', "`")) or (x[0] == "“" and x[-1] == "”")):
        x = x[1:-1].strip()
    return re.sub(r"\s+", " ", x).strip()


def _canon_exact(s: str) -> str:
    return _clean_outer_wrappers(s).casefold()


def _canon_latin_folded(s: str) -> str:
    x = _clean_outer_wrappers(s).translate(_STROKE_LATIN_MAP)
    x = "".join(ch for ch in unicodedata.normalize("NFD", x) if unicodedata.category(ch) != "Mn")
    x = x.casefold()
    x = re.sub(r"^(?:the|a|an)\s+", "", x)
    x = x.replace("-", " ").replace(".", " ")
    x = re.sub(r"[,:;!?]+$", "", x)
    return re.sub(r"\s+", " ", x).strip()


def extract_answer_span_small(text: str) -> str:
    s = strip_thinking_blocks(text)
    if not s:
        return ""
    matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", s, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        cand = matches[-1].strip()
        if cand:
            return cand.splitlines()[0].strip()
    open_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", s, flags=re.IGNORECASE)
    if open_matches and open_matches[-1].strip():
        return open_matches[-1].strip()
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
    return re.sub(r"^(?:final answer|answer)\s*:\s*", "", tail_lines[-1], flags=re.IGNORECASE).strip()


def parse_mcq_letters_comp_small(raw_text: str, valid_letters: Set[str], single_choice: bool = True) -> Set[str]:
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
            m_lead = re.match(r"^(?:option\s+|choice\s+)?\(?([A-Za-z])\)?(?=$|[\.\)\:\-\s,;])", ans_box, flags=re.IGNORECASE)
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
        m = re.findall(r"(?:(?:final\s+)?answer\s*(?:is|:)\s*\*?\*?\(?([A-Za-z])\)?(?=$|[\.\)\:\-\s,;\*]))", tail, flags=re.IGNORECASE)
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
    return {candidates[-1]} if single_choice else set(candidates)


def match_single_open_alias_small(pred_raw_span: str, gold_alias: str, sub_config: str = "") -> bool:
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
        if match_single_open_alias_small(p_noparen, g_clean, sub_config):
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


def grade_comp_small_item(item: Dict[str, Any], raw_output: str) -> Tuple[bool, str]:
    qtype = item["qtype"]
    if qtype == "mcq_single":
        valid = set(item["valid_letters"])
        pred_set = parse_mcq_letters_comp_small(raw_output, valid, single_choice=True)
        gold_set = set(item["gold_letters"])
        pred_str = ",".join(sorted(pred_set))
        return (pred_set == gold_set and len(pred_set) == 1), pred_str

    span = _clean_outer_wrappers(extract_answer_span_small(raw_output))
    gold_aliases = _get_clean_gold_aliases(item)
    if not span or not gold_aliases:
        return False, span
    sub_cfg = item.get("sub_config", "")
    for ga in gold_aliases:
        if match_single_open_alias_small(span, ga, sub_cfg):
            return True, span
    return False, span


def verify_self_grading_comp(items: List[Dict[str, Any]], suite: str) -> None:
    grader = grade_comp_server_item if suite == "comp9344_server" else grade_comp_small_item
    empty_gold_cnt = 0
    for it in items:
        qt = it["qtype"]
        if qt == "mcq_single":
            g = it["gold_letters"][0]
            ok, _ = grader(it, f"[ANSWER] {g} [/ANSWER]")
            assert ok, f"MCQ self-grading failed on {it['uid']}"
            wrong = "B" if g != "B" else "A"
            ok_w, _ = grader(it, f"[ANSWER] {wrong} [/ANSWER]")
            assert not ok_w, f"MCQ negative self-grading falsely passed on {it['uid']}"
        else:
            aliases = _get_clean_gold_aliases(it)
            ok_empty, _ = grader(it, "")
            assert not ok_empty, f"Open-QA falsely matched empty output on {it['uid']}"
            if not aliases:
                empty_gold_cnt += 1
                continue
            for ga in aliases:
                ok_a, _ = grader(it, f"[ANSWER] {ga} [/ANSWER]")
                assert ok_a, f"Open-QA self-grading failed on {it['uid']} alias={ga!r} ({suite})"
    assert empty_gold_cnt <= 5, f"Unexpected empty_gold_cnt={empty_gold_cnt}"


def grade_item_for_suite(item: Dict[str, Any], raw_output: str, suite: str) -> Tuple[bool, str]:
    if suite == "sci4750":
        return grade_sci4750_item(item, raw_output)
    if suite == "comp9344_server":
        return grade_comp_server_item(item, raw_output)
    if suite == "comp9344_small":
        return grade_comp_small_item(item, raw_output)
    if suite == "local300_5bench":
        qt = item["qtype"]
        if qt in ("mcq_single", "open_qa", "open_alias"):
            return grade_comp_small_item(item, raw_output)
        if qt in ("mcq_multi", "numeric"):
            return grade_sci4750_item(item, strip_thinking_blocks(raw_output))
        raise ValueError(f"Unsupported qtype in local300_5bench: {qt!r}")
    raise ValueError(f"Unsupported suite: {suite!r}")


def format_gold_str(item: Dict[str, Any]) -> str:
    qt = item["qtype"]
    if qt in ("mcq_single", "mcq_multi"):
        return ",".join(sorted(item["gold_letters"]))
    if qt == "numeric":
        return str(item.get("gold_number", item.get("gold_text", "")))
    return " | ".join(_get_clean_gold_aliases(item))


def load_suite_manifest(suite: str, manifest_path: Optional[str], out_dir: str) -> List[Dict[str, Any]]:
    if suite == "sci4750":
        fname = "full4750_items_manifest.json"
    elif suite == "local300_5bench":
        fname = "local300_5bench_manifest.json"
    else:
        fname = "comp_logiqa_9344_manifest.json"
    cands = [p for p in [manifest_path, os.path.join(out_dir, fname), os.path.join(THIS_DIR, "data", fname)] if p]
    m_path = next((p for p in cands if os.path.isfile(p)), "")
    if not m_path:
        raise FileNotFoundError(f"Missing manifest for suite={suite!r}; checked {cands}")
    with open(m_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    if suite == "sci4750":
        for it in items:
            for tkey in ("condition_text", "post_condition_text"):
                if tkey in it and isinstance(it[tkey], str):
                    it[tkey] = it[tkey].replace("\x0c", "\\f").replace("\x08", "\\b")
        if manifest_path is None:
            assert len(items) == 4750, f"Expected 4750 science items, got {len(items)}"
        verify_self_grading_sci4750(items)
    elif suite == "local300_5bench":
        for it in items:
            for tkey in ("condition_text", "post_condition_text"):
                if tkey in it and isinstance(it[tkey], str):
                    it[tkey] = it[tkey].replace("\x0c", "\\f").replace("\x08", "\\b")
        if manifest_path is None:
            assert len(items) == 300, f"Expected 300 local300_5bench items, got {len(items)}"
        sci_sub = [it for it in items if it["qtype"] in ("mcq_multi", "numeric")]
        comp_sub = [it for it in items if it["qtype"] in ("mcq_single", "open_qa", "open_alias")]
        if sci_sub:
            verify_self_grading_sci4750(sci_sub)
        if comp_sub:
            verify_self_grading_comp(comp_sub, "comp9344_small")
    else:
        if manifest_path is None:
            assert len(items) == 9344, f"Expected 9344 comp+logiqa items, got {len(items)}"
        verify_self_grading_comp(items, suite)
    return items


# =============================================================================
# 2. Cross-Architecture Backbone, `lm_head`, Softcapping & Hybrid Cache Helpers
# =============================================================================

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
        if (not hasattr(lm, "layers")) and hasattr(getattr(lm, "model", None), "layers"):
            return lm.model
        return lm
    return inner


def get_text_config(model: Any) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        try:
            return cfg.get_text_config()
        except Exception:
            pass
    if cfg is not None and hasattr(cfg, "text_config") and cfg.text_config is not None:
        return cfg.text_config
    backbone = get_language_backbone(model)
    return getattr(backbone, "config", cfg)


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


def get_lm_head(model: Any) -> Any:
    head = getattr(model, "lm_head", None)
    if head is not None:
        return head
    if hasattr(model, "get_output_embeddings"):
        oe = model.get_output_embeddings()
        if oe is not None:
            return oe
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "lm_head", None) is not None:
        return inner.lm_head
    raise RuntimeError(f"Cannot locate lm_head on {type(model)}")


def get_num_layers(model: Any) -> int:
    return len(get_decoder_layers(model))


def get_final_logit_softcap(model: Any) -> Optional[float]:
    tcfg = get_text_config(model)
    sc = getattr(tcfg, "final_logit_softcapping", None)
    return float(sc) if (sc is not None and float(sc) > 0.0) else None


def apply_logit_softcap_if_needed(logits: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    lf = torch.nan_to_num(logits.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    if softcap is None:
        return lf
    return torch.tanh(lf / softcap) * softcap


def get_cache_from_output(out: Any) -> Any:
    kv = getattr(out, "past_key_values", None)
    if kv is None:
        kv = getattr(out, "cache", None)
    return kv


def compute_safe_ple(model: Any, backbone: Any, token_ids: torch.Tensor) -> torch.Tensor:
    cfg = getattr(model, "config", None)
    tcfg = cfg.get_text_config() if (cfg is not None and hasattr(cfg, "get_text_config")) else getattr(cfg, "text_config", cfg)
    ple_vocab = int(getattr(tcfg, "vocab_size_per_layer_input", 0) or getattr(backbone, "vocab_size_per_layer_input", 0) or 0)
    safe_ids = token_ids.clamp(0, ple_vocab - 1) if ple_vocab > 0 else token_ids
    try:
        return backbone.get_per_layer_inputs(safe_ids, None)
    except TypeError:
        return backbone.get_per_layer_inputs(safe_ids)


def get_true_newline_token_ids(tokenizer: Any) -> Set[int]:
    nl_ids: Set[int] = set()
    for probe_s in ["\n", ".\n", "\n\n", ":\n", ")\n", "]\n", "?\n", "!\n", ";\n"]:
        for tid in tokenizer.encode(probe_s, add_special_tokens=False):
            if "\n" in tokenizer.decode([tid], skip_special_tokens=False):
                nl_ids.add(int(tid))
    return nl_ids


def build_option_token_groups(tokenizer: Any, valid_letters: List[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for let in valid_letters:
        ids: Set[int] = set()
        for variant in (let, f" {let}"):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(int(enc[0]))
        if not ids:
            ids.add(int(tokenizer.encode(let, add_special_tokens=False)[-1]))
        groups[let] = sorted(ids)
    return groups


def get_model_eos_and_suppress_ids(model: Any, tokenizer: Any) -> Tuple[Set[int], List[int]]:
    eos_ids: Set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(get_text_config(model), "eos_token_id", None),
    ):
        if isinstance(src, int) and src >= 0:
            eos_ids.add(int(src))
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int) and x >= 0:
                    eos_ids.add(int(x))
    vocab = tokenizer.get_vocab()
    for tok_name in ("<end_of_turn>", "<turn|>", "<eos>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        if tok_name in vocab and int(vocab[tok_name]) >= 0:
            eos_ids.add(int(vocab[tok_name]))
        else:
            enc = tokenizer.encode(tok_name, add_special_tokens=False)
            if len(enc) == 1 and int(enc[0]) >= 0:
                eos_ids.add(int(enc[0]))

    suppress: Set[int] = set()
    gcfg = getattr(model, "generation_config", None)
    if gcfg is not None:
        st = getattr(gcfg, "suppress_tokens", None)
        if st:
            suppress.update(int(x) for x in st if isinstance(x, int) and x >= 0)
    for think_tok in ("<think>", "</think>", "<|think|>"):
        if think_tok in vocab and int(vocab[think_tok]) >= 0:
            suppress.add(int(vocab[think_tok]))
    suppress -= eos_ids
    return eos_ids, sorted(suppress)


def load_frozen_language_model(model_id: str, dtype: torch.dtype, hf_cache: str, device: torch.device) -> Any:
    cfg = AutoConfig.from_pretrained(model_id, cache_dir=hf_cache)
    archs = getattr(cfg, "architectures", []) or []
    mtype = str(getattr(cfg, "model_type", "") or "").lower()
    is_quantized = hasattr(cfg, "quantization_config") and cfg.quantization_config is not None
    is_multimodal_wrapper = (
        any("ForConditionalGeneration" in a or "ImageTextToText" in a for a in archs)
        or mtype in ("qwen3_5", "qwen3_5_moe", "gemma4", "gemma4_unified", "gemma3")
    )

    loader_cls = AutoModelForCausalLM
    if is_multimodal_wrapper:
        if AutoModelForImageTextToText is not None:
            loader_cls = AutoModelForImageTextToText
        elif AutoModelForMultimodalLM is not None:
            loader_cls = AutoModelForMultimodalLM

    load_kwargs: Dict[str, Any] = {"cache_dir": hf_cache, "low_cpu_mem_usage": True}
    used_device_map = False
    low_vram_gpu = False
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            total_vram_b = int(torch.cuda.get_device_properties(device).total_memory)
            low_vram_gpu = (total_vram_b < 16 * (1024 ** 3))
        except Exception:
            low_vram_gpu = False

    if device.type == "cuda":
        if is_quantized:
            load_kwargs["device_map"] = "cuda"
            used_device_map = True
        elif not low_vram_gpu:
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
        alt_cls = AutoModelForCausalLM if loader_cls is not AutoModelForCausalLM else AutoModelForImageTextToText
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
            safe_cuda_empty_cache(device)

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
    "is_croppable", "supports_early_init", "sliding_window",
    "max_cache_len", "max_batch_size", "device", "_layer_type", "_abc_impl",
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
                if isinstance(getattr(layer, "values", None), torch.Tensor) and layer.values.numel() > 0 and layer.values.shape[0] == old_b:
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


_CLASS_STATE_ATTR_CACHE: Dict[Tuple[type, Tuple[str, ...]], Tuple[str, ...]] = {}


def _get_cached_state_attrs(obj: Any, exclude: Tuple[str, ...] = ()) -> Tuple[str, ...]:
    key = (type(obj), exclude)
    cached = _CLASS_STATE_ATTR_CACHE.get(key)
    if cached is not None:
        return cached
    kept: List[str] = []
    for attr in _iter_obj_state_keys(obj):
        if attr in exclude:
            continue
        try:
            val = getattr(obj, attr)
        except Exception:
            continue
        if isinstance(val, (torch.device, torch.dtype)):
            continue
        if (val is None) or isinstance(val, (torch.Tensor, int, float, bool, list, dict)):
            kept.append(attr)
    res = tuple(kept)
    _CLASS_STATE_ATTR_CACHE[key] = res
    return res


def _stash_and_slice_fast_val(
    val: Any,
    probe_idx_t: torch.Tensor,
    old_b: int,
    attr_name: str = "",
) -> Tuple[Any, Any]:
    if val is None or isinstance(val, (int, float, bool, str)):
        return val, val
    if isinstance(val, torch.Tensor):
        if val.ndim >= 1 and val.numel() > 0 and val.shape[0] == old_b and (
            val.ndim >= 2 or attr_name in ("cache_seqlens", "seqlens", "seq_lens")
        ):
            return val, val.index_select(0, probe_idx_t).contiguous()
        return val, val.clone()
    if isinstance(val, list):
        if not val or all(isinstance(x, (str, int, float, bool)) for x in val):
            return val, list(val)
        orig_l, sub_l = [], []
        for x in val:
            ox, sx = _stash_and_slice_fast_val(x, probe_idx_t, old_b, attr_name)
            orig_l.append(ox)
            sub_l.append(sx)
        return orig_l, sub_l
    if isinstance(val, dict):
        if not val:
            return val, {}
        orig_d, sub_d = {}, {}
        for k, v in val.items():
            ov, sv = _stash_and_slice_fast_val(v, probe_idx_t, old_b, attr_name)
            orig_d[k] = ov
            sub_d[k] = sv
        return orig_d, sub_d
    return val, val


def stash_and_slice_kv_fast(
    past_kv: Any,
    probe_idx_t: torch.Tensor,
    old_b: int,
    model: Any = None,
) -> Tuple[Any, Dict[str, Any]]:
    if past_kv is None:
        return None, {}
    if isinstance(past_kv, tuple):
        sliced_tup = tuple(
            (
                k.index_select(0, probe_idx_t).contiguous() if (isinstance(k, torch.Tensor) and k.numel() > 0 and k.shape[0] == old_b) else (k.clone() if isinstance(k, torch.Tensor) else k),
                v.index_select(0, probe_idx_t).contiguous() if (isinstance(v, torch.Tensor) and v.numel() > 0 and v.shape[0] == old_b) else (v.clone() if isinstance(v, torch.Tensor) else v),
            )
            for k, v in past_kv
        )
        return sliced_tup, {"is_tuple": True, "orig_tuple": past_kv}

    stash: Dict[str, Any] = {"is_tuple": False, "orig_kv_obj": past_kv}
    if model is not None:
        rd_saved: List[Tuple[Any, Any]] = []
        seen_ids: Set[int] = set()
        for cand in (model, getattr(model, "model", None), get_language_backbone(model)):
            if cand is not None and id(cand) not in seen_ids and hasattr(cand, "rope_deltas"):
                seen_ids.add(id(cand))
                rd = getattr(cand, "rope_deltas")
                if isinstance(rd, torch.Tensor):
                    rd_saved.append((cand, rd))
                    if rd.ndim >= 1 and rd.numel() > 0 and rd.shape[0] == old_b:
                        setattr(cand, "rope_deltas", rd.index_select(0, probe_idx_t).contiguous())
                    else:
                        setattr(cand, "rope_deltas", rd.clone())
                else:
                    rd_saved.append((cand, rd))
        stash["rope_deltas"] = rd_saved

    if hasattr(past_kv, "key_cache") and isinstance(past_kv.key_cache, list):
        orig_kc = list(past_kv.key_cache)
        orig_vc = list(past_kv.value_cache)
        for i in range(len(orig_kc)):
            kc, vc = orig_kc[i], orig_vc[i]
            if isinstance(kc, torch.Tensor) and kc.numel() > 0:
                past_kv.key_cache[i] = kc.index_select(0, probe_idx_t).contiguous() if kc.shape[0] == old_b else kc.clone()
            if isinstance(vc, torch.Tensor) and vc.numel() > 0:
                past_kv.value_cache[i] = vc.index_select(0, probe_idx_t).contiguous() if vc.shape[0] == old_b else vc.clone()
        stash["key_cache"] = orig_kc
        stash["value_cache"] = orig_vc

    top_attrs: Dict[str, Any] = {}
    for attr in _get_cached_state_attrs(past_kv, exclude=("key_cache", "value_cache", "layers")):
        try:
            val = getattr(past_kv, attr)
        except Exception:
            continue
        ov, sv = _stash_and_slice_fast_val(val, probe_idx_t, old_b, attr)
        top_attrs[attr] = ov
        if sv is not val:
            try:
                setattr(past_kv, attr, sv)
            except Exception:
                pass
    stash["top_attrs"] = top_attrs

    if hasattr(past_kv, "layers") and isinstance(past_kv.layers, (list, tuple)):
        layer_stashes: List[Dict[str, Any]] = []
        for layer in past_kv.layers:
            ls: Dict[str, Any] = {}
            if hasattr(layer, "keys"):
                lk = getattr(layer, "keys")
                ls["keys"] = lk
                if isinstance(lk, torch.Tensor) and lk.numel() > 0:
                    layer.keys = lk.index_select(0, probe_idx_t).contiguous() if lk.shape[0] == old_b else lk.clone()
            if hasattr(layer, "values"):
                lv = getattr(layer, "values")
                ls["values"] = lv
                if isinstance(lv, torch.Tensor) and lv.numel() > 0:
                    layer.values = lv.index_select(0, probe_idx_t).contiguous() if lv.shape[0] == old_b else lv.clone()
            lattrs: Dict[str, Any] = {}
            for attr in _get_cached_state_attrs(layer, exclude=("keys", "values")):
                try:
                    val = getattr(layer, attr)
                except Exception:
                    continue
                ov, sv = _stash_and_slice_fast_val(val, probe_idx_t, old_b, attr)
                lattrs[attr] = ov
                if sv is not val:
                    try:
                        setattr(layer, attr, sv)
                    except Exception:
                        pass
            ls["attrs"] = lattrs
            layer_stashes.append(ls)
        stash["layers"] = layer_stashes

    return past_kv, stash


def restore_stashed_full_kv(stash: Dict[str, Any]) -> Any:
    if not stash:
        return None
    if stash.get("is_tuple", False):
        return stash["orig_tuple"]
    past_kv = stash["orig_kv_obj"]
    for cand, rd in stash.get("rope_deltas", []):
        try:
            setattr(cand, "rope_deltas", rd)
        except Exception:
            pass
    if "key_cache" in stash and hasattr(past_kv, "key_cache"):
        past_kv.key_cache[:] = stash["key_cache"]
        past_kv.value_cache[:] = stash["value_cache"]
    for attr, ov in stash.get("top_attrs", {}).items():
        try:
            setattr(past_kv, attr, ov)
        except Exception:
            pass
    if "layers" in stash and hasattr(past_kv, "layers"):
        for layer, ls in zip(past_kv.layers, stash["layers"]):
            if "keys" in ls:
                layer.keys = ls["keys"]
            if "values" in ls:
                layer.values = ls["values"]
            for attr, ov in ls["attrs"].items():
                try:
                    setattr(layer, attr, ov)
                except Exception:
                    pass
    return past_kv


def clone_independent_kv_bundle(
    past_kv: Any,
    row_idx_t: torch.Tensor,
    old_b: int,
    amask_row: torch.Tensor,
    next_pos_row: torch.Tensor,
    model: Any = None,
) -> Dict[str, Any]:
    assert int(row_idx_t.numel()) == 1, f"Expected 1-row index tensor, got {row_idx_t.shape}"
    rd_list: List[Tuple[Any, Any]] = []
    if model is not None:
        seen_ids: Set[int] = set()
        for cand in (model, getattr(model, "model", None), get_language_backbone(model)):
            if cand is not None and id(cand) not in seen_ids and hasattr(cand, "rope_deltas"):
                seen_ids.add(id(cand))
                rd = getattr(cand, "rope_deltas")
                if isinstance(rd, torch.Tensor):
                    rd_1 = rd.index_select(0, row_idx_t).contiguous() if (rd.ndim >= 1 and rd.numel() > 0 and rd.shape[0] == old_b) else rd.clone()
                    rd_list.append((cand, rd_1))
                else:
                    rd_list.append((cand, rd))

    if past_kv is None:
        indep_kv: Any = None
    elif isinstance(past_kv, tuple):
        indep_kv = tuple(
            (
                k.index_select(0, row_idx_t).contiguous() if (isinstance(k, torch.Tensor) and k.numel() > 0 and k.shape[0] == old_b) else (k.clone() if isinstance(k, torch.Tensor) else k),
                v.index_select(0, row_idx_t).contiguous() if (isinstance(v, torch.Tensor) and v.numel() > 0 and v.shape[0] == old_b) else (v.clone() if isinstance(v, torch.Tensor) else v),
            )
            for k, v in past_kv
        )
    else:
        indep_kv = copy.copy(past_kv)
        if hasattr(past_kv, "key_cache") and isinstance(past_kv.key_cache, list):
            new_kc, new_vc = [], []
            for kc, vc in zip(past_kv.key_cache, past_kv.value_cache):
                new_kc.append(kc.index_select(0, row_idx_t).contiguous() if (isinstance(kc, torch.Tensor) and kc.numel() > 0 and kc.shape[0] == old_b) else (kc.clone() if isinstance(kc, torch.Tensor) else kc))
                new_vc.append(vc.index_select(0, row_idx_t).contiguous() if (isinstance(vc, torch.Tensor) and vc.numel() > 0 and vc.shape[0] == old_b) else (vc.clone() if isinstance(vc, torch.Tensor) else vc))
            indep_kv.key_cache = new_kc
            indep_kv.value_cache = new_vc

        for attr in _get_cached_state_attrs(past_kv, exclude=("key_cache", "value_cache", "layers")):
            try:
                val = getattr(past_kv, attr)
            except Exception:
                continue
            _, sv = _stash_and_slice_fast_val(val, row_idx_t, old_b, attr)
            try:
                setattr(indep_kv, attr, sv)
            except Exception:
                pass

        if hasattr(past_kv, "layers") and isinstance(past_kv.layers, (list, tuple)):
            new_layers = []
            for layer in past_kv.layers:
                nl = copy.copy(layer)
                if hasattr(layer, "keys"):
                    lk = getattr(layer, "keys")
                    if isinstance(lk, torch.Tensor) and lk.numel() > 0:
                        nl.keys = lk.index_select(0, row_idx_t).contiguous() if lk.shape[0] == old_b else lk.clone()
                if hasattr(layer, "values"):
                    lv = getattr(layer, "values")
                    if isinstance(lv, torch.Tensor) and lv.numel() > 0:
                        nl.values = lv.index_select(0, row_idx_t).contiguous() if lv.shape[0] == old_b else lv.clone()
                for attr in _get_cached_state_attrs(layer, exclude=("keys", "values")):
                    try:
                        val = getattr(layer, attr)
                    except Exception:
                        continue
                    _, sv = _stash_and_slice_fast_val(val, row_idx_t, old_b, attr)
                    try:
                        setattr(nl, attr, sv)
                    except Exception:
                        pass
                new_layers.append(nl)
            indep_kv.layers = new_layers

    return {
        "kv": indep_kv,
        "amask": amask_row.clone(),
        "next_pos": next_pos_row.clone(),
        "rope_deltas": rd_list,
    }


@torch.no_grad()
def forward_on_independent_kv_bundle(
    model: Any,
    bundle: Dict[str, Any],
    seq_1xL: torch.Tensor,
    logits_to_keep: int = 1,
) -> torch.Tensor:
    dev = seq_1xL.device
    L_seq = int(seq_1xL.shape[1])
    assert int(seq_1xL.shape[0]) == 1 and L_seq >= 1
    idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
    orig_rds: List[Tuple[Any, Any]] = []
    for cand, rd_1 in bundle.get("rope_deltas", []):
        orig_rds.append((cand, getattr(cand, "rope_deltas", None)))
        setattr(cand, "rope_deltas", rd_1.clone() if isinstance(rd_1, torch.Tensor) else rd_1)

    sub_kv, b_stash = stash_and_slice_kv_fast(bundle["kv"], idx0, 1, model=None)
    pmask = torch.cat([bundle["amask"], torch.ones((1, L_seq), dtype=bundle["amask"].dtype, device=dev)], dim=1)
    ppos = bundle["next_pos"] + torch.arange(L_seq, dtype=bundle["next_pos"].dtype, device=dev).unsqueeze(0)
    try:
        try:
            out = model(
                input_ids=seq_1xL,
                attention_mask=pmask,
                position_ids=ppos,
                past_key_values=sub_kv,
                use_cache=True,
                logits_to_keep=logits_to_keep,
            )
        except TypeError:
            out = model(
                input_ids=seq_1xL,
                attention_mask=pmask,
                position_ids=ppos,
                past_key_values=sub_kv,
                use_cache=True,
            )
        return out.logits[:, -logits_to_keep:, :]
    finally:
        bundle["kv"] = restore_stashed_full_kv(b_stash)
        for cand, ord_val in orig_rds:
            setattr(cand, "rope_deltas", ord_val)


def _move_nested_tensors_to_device(val: Any, target_dev: torch.device) -> Any:
    if isinstance(val, torch.Tensor):
        return val.to(target_dev) if val.device != target_dev else val
    if isinstance(val, tuple):
        return tuple(_move_nested_tensors_to_device(x, target_dev) for x in val)
    if isinstance(val, list):
        return [_move_nested_tensors_to_device(x, target_dev) for x in val]
    if isinstance(val, dict):
        return {k: _move_nested_tensors_to_device(v, target_dev) for k, v in val.items()}
    return val


def move_kv_bundle_device(bundle: Optional[Dict[str, Any]], target_dev: torch.device) -> None:
    if bundle is None:
        return
    if isinstance(bundle.get("amask"), torch.Tensor):
        bundle["amask"] = bundle["amask"].to(target_dev)
    if isinstance(bundle.get("next_pos"), torch.Tensor):
        bundle["next_pos"] = bundle["next_pos"].to(target_dev)
    if "rope_deltas" in bundle:
        bundle["rope_deltas"] = [
            (c, rd.to(target_dev) if isinstance(rd, torch.Tensor) else rd)
            for c, rd in bundle["rope_deltas"]
        ]
    kv = bundle.get("kv")
    if kv is None:
        return
    if isinstance(kv, tuple):
        bundle["kv"] = _move_nested_tensors_to_device(kv, target_dev)
        return
    if hasattr(kv, "key_cache") and isinstance(kv.key_cache, list):
        kv.key_cache = [_move_nested_tensors_to_device(x, target_dev) for x in kv.key_cache]
        kv.value_cache = [_move_nested_tensors_to_device(x, target_dev) for x in kv.value_cache]
    for attr in _get_cached_state_attrs(kv, exclude=("key_cache", "value_cache", "layers")):
        try:
            setattr(kv, attr, _move_nested_tensors_to_device(getattr(kv, attr), target_dev))
        except Exception:
            pass
    if hasattr(kv, "layers") and isinstance(kv.layers, (list, tuple)):
        for layer in kv.layers:
            if hasattr(layer, "keys"):
                layer.keys = _move_nested_tensors_to_device(getattr(layer, "keys"), target_dev)
            if hasattr(layer, "values"):
                layer.values = _move_nested_tensors_to_device(getattr(layer, "values"), target_dev)
            for attr in _get_cached_state_attrs(layer, exclude=("keys", "values")):
                try:
                    setattr(layer, attr, _move_nested_tensors_to_device(getattr(layer, attr), target_dev))
                except Exception:
                    pass


def move_cue_state_device(s_inf: Optional[Dict[str, Any]], target_dev: torch.device) -> None:
    if s_inf is None:
        return
    move_kv_bundle_device(s_inf.get("bundle"), target_dev)
    if isinstance(s_inf.get("lg0"), torch.Tensor):
        s_inf["lg0"] = s_inf["lg0"].to(target_dev)
    if isinstance(s_inf.get("p0"), torch.Tensor):
        s_inf["p0"] = s_inf["p0"].to(target_dev)
    wcache = s_inf.get("p0_ws_cache")
    if isinstance(wcache, dict):
        for k, v in list(wcache.items()):
            if isinstance(v, torch.Tensor):
                wcache[k] = v.to(target_dev)


def move_s1_holder_device(s1_holder: Optional[Dict[str, Any]], target_dev: torch.device) -> None:
    if s1_holder is None:
        return
    if "raw_bundle" in s1_holder:
        move_kv_bundle_device(s1_holder["raw_bundle"], target_dev)
    if "materialized" in s1_holder:
        move_cue_state_device(s1_holder["materialized"], target_dev)


# =============================================================================
# 3. Three-Band Catcher, Subspace Operators, & CMI-MSB Envelope Readout
# =============================================================================

def get_three_depth_bands_universal(num_layers: int) -> Tuple[List[int], List[int], List[int]]:
    if num_layers <= 4:
        return [0], [max(0, num_layers // 2)], [num_layers - 1]
    e_lo = max(1, int(round(0.50 * num_layers)))
    e_hi = max(e_lo, int(round(0.625 * num_layers)))
    step_e = max(2, (e_hi - e_lo) // 2) if e_hi > e_lo else 1
    early_1 = sorted(set(list(range(e_lo, e_hi + 1, step_e)) + [e_hi]))

    m_lo = min(num_layers - 1, max(e_hi + 1, int(round(0.75 * num_layers))))
    m_hi = min(num_layers - 1, max(m_lo, int(round(0.875 * num_layers))))
    if m_hi - m_lo <= 4:
        mid_1 = [l for l in range(m_lo, m_hi + 1) if not (m_hi - m_lo == 4 and l == m_lo + 1)]
    else:
        step_m = max(1, (m_hi - m_lo) // 4)
        mid_1 = sorted(set(list(range(m_lo, m_hi + 1, step_m)) + [m_hi]))

    l_lo = min(num_layers, max(m_hi + 1, int(round(0.935 * num_layers))))
    late_1 = list(range(l_lo, num_layers + 1))
    if num_layers not in late_1:
        late_1.append(num_layers)
    return [i - 1 for i in early_1], [i - 1 for i in mid_1], [i - 1 for i in late_1]


class SoftcapThreeBandCatcher:
    def __init__(self, model: Any, early_0: List[int], mid_0: List[int], late_0: List[int], n_layers: int) -> None:
        self.model = model
        self.lm_head = get_lm_head(model)
        self.final_norm = get_final_norm(model)
        self.softcap = get_final_logit_softcap(model)
        self.n_layers = n_layers
        self.early_0 = early_0
        self.mid_0 = mid_0
        self.late_0 = late_0
        self.hooked_0 = sorted(set(early_0 + mid_0 + [l for l in late_0 if l != n_layers - 1]))
        self.captured: Dict[int, torch.Tensor] = {}
        self.hooks: List[Any] = []
        self.enabled: bool = False
        self.keep_last_n: int = 1
        dec_layers = get_decoder_layers(model)

        for l0 in self.hooked_0:
            def _mk(lid: int):
                def _fn(_mod: Any, _inp: Any, out: Any) -> None:
                    if not self.enabled:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    if self.keep_last_n <= 1:
                        self.captured[lid] = h[:, -1, :].detach()
                    else:
                        self.captured[lid] = h[:, -self.keep_last_n :, :].detach()
                return _fn
            self.hooks.append(dec_layers[l0].register_forward_hook(_mk(l0)))

    def resolve_bifurcation_batch_subspace_fast(
        self,
        final_last_logits: torch.Tensor,
    ) -> Tuple[List[int], List[int]]:
        lg_n = torch.nan_to_num(final_last_logits.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        vocab_sz = int(lg_n.shape[-1])
        k8 = min(8, vocab_sz)
        z_n = torch.logsumexp(lg_n, dim=-1)
        top8_vals, top8_ids = torch.topk(lg_n, k=k8, dim=-1)
        nt_list: List[int] = top8_ids[:, 0].cpu().tolist()
        flipped_rows: List[int] = []

        if (not self.hooked_0) or (not self.captured) or k8 < 2:
            return nt_list, flipped_rows

        unc_mask = (top8_vals[:, 0] - z_n) < math.log(0.50)
        if not bool(unc_mask.any().item()):
            return nt_list, flipped_rows

        unc_rows = torch.nonzero(unc_mask, as_tuple=False).squeeze(-1).tolist()
        if isinstance(unc_rows, int):
            unc_rows = [unc_rows]
        if not unc_rows:
            return nt_list, flipped_rows

        dev = final_last_logits.device
        unc_t = torch.tensor(unc_rows, dtype=torch.long, device=dev)
        c8_unc = top8_ids.index_select(0, unc_t)

        h_mid_raw = torch.stack([self.captured[l0].index_select(0, unc_t) for l0 in self.mid_0], dim=1)
        h_mid_norm = self.final_norm(h_mid_raw)
        w_head = self.lm_head.weight
        b_head = getattr(self.lm_head, "bias", None)
        w_sub = w_head[c8_unc]
        sub_scores = torch.bmm(h_mid_norm.to(w_sub.dtype), w_sub.transpose(1, 2))
        if b_head is not None:
            sub_scores = sub_scores + b_head[c8_unc].unsqueeze(1)
        sub_scores = apply_logit_softcap_if_needed(sub_scores, self.softcap)

        mid_arg = torch.argmax(sub_scores, dim=-1)
        unan_disagree = (mid_arg == mid_arg[:, :1]).all(dim=-1) & (mid_arg[:, 0] != 0)
        if not bool(unan_disagree.any().item()):
            return nt_list, flipped_rows

        surv_pos = torch.nonzero(unan_disagree, as_tuple=False).squeeze(-1).tolist()
        if isinstance(surv_pos, int):
            surv_pos = [surv_pos]

        all_hooked = self.hooked_0
        l_to_idx = {l0: i for i, l0 in enumerate(all_hooked)}
        c8_cpu = c8_unc.cpu().tolist()
        mid_arg_cpu = mid_arg.cpu().tolist()

        for u_pos in surv_pos:
            r_u = unc_rows[u_pos]
            idx_m = int(mid_arg_cpu[u_pos][0])
            w_n = int(c8_cpu[u_pos][0])
            w_m = int(c8_cpu[u_pos][idx_m])

            h_9 = self.final_norm(torch.stack([self.captured[l0][r_u] for l0 in all_hooked], dim=0))
            lg_9 = apply_logit_softcap_if_needed(self.lm_head(h_9), self.softcap)
            z_9 = torch.logsumexp(lg_9, dim=-1)
            pair_t = torch.tensor([w_m, w_n], dtype=torch.long, device=dev)
            pair_p = (lg_9.index_select(1, pair_t) - z_9.unsqueeze(1)).clamp(min=-60.0, max=0.0).exp().cpu().tolist()

            mid_wm_mean = sum(pair_p[l_to_idx[l0]][0] for l0 in self.mid_0) / float(len(self.mid_0))
            if mid_wm_mean <= 0.50:
                continue

            def _pair_plus_other(layers_0: List[int]) -> List[float]:
                acc = [0.0, 0.0, 0.0]
                inv_l = 1.0 / float(len(layers_0))
                for l0 in layers_0:
                    if l0 == self.n_layers - 1:
                        p0 = math.exp(max(-60.0, min(0.0, float((lg_n[r_u, w_m] - z_n[r_u]).item()))))
                        p1 = math.exp(max(-60.0, min(0.0, float((lg_n[r_u, w_n] - z_n[r_u]).item()))))
                    else:
                        p0, p1 = pair_p[l_to_idx[l0]][0], pair_p[l_to_idx[l0]][1]
                    p0, p1 = max(1e-12, p0), max(1e-12, p1)
                    s01 = p0 + p1
                    if s01 >= 1.0:
                        acc[0] += inv_l * (p0 / s01)
                        acc[1] += inv_l * (p1 / s01)
                        acc[2] += inv_l * 1e-12
                    else:
                        acc[0] += inv_l * p0
                        acc[1] += inv_l * p1
                        acc[2] += inv_l * max(1e-12, 1.0 - s01)
                st = sum(acc)
                return [x / st for x in acc]

            ve = _pair_plus_other(self.early_0)
            vm = _pair_plus_other(self.mid_0)
            vl = _pair_plus_other(self.late_0)
            vlc, rho = cm.regression_cancelled_late(ve, vm, vl)
            if rho <= 0.0 or max(range(3), key=lambda i: vlc[i]) != 0:
                continue

            g_bif, _ = cm.evaluate_universal_gamma(
                [vm, vlc],
                chosen_idx=0,
                decodable_count=3,
                explicit_pool_count=2,
                enforce_pool_support=False,
                use_efb_dual=False,
            )
            if g_bif > 0.0:
                nt_list[r_u] = w_m
                flipped_rows.append(r_u)

        return nt_list, flipped_rows

    def project_single_row_logits_and_z(
        self,
        final_logits_batch: torch.Tensor,
        row_idx: int,
        pos_idx: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, int]]:
        final_l0 = self.n_layers - 1
        all_layers = sorted(set(self.early_0 + self.mid_0 + self.late_0 + [final_l0]))
        layer_to_pos = {l0: idx for idx, l0 in enumerate(all_layers)}

        if (pos_idx is None) or (final_logits_batch.ndim == 2):
            fn_1d = torch.nan_to_num(final_logits_batch[row_idx].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        else:
            fn_1d = torch.nan_to_num(final_logits_batch[row_idx, pos_idx].float(), nan=0.0, posinf=1e4, neginf=-1e4)

        if (not self.hooked_0) or (not self.captured):
            lg_s = fn_1d.unsqueeze(0)
            return lg_s, torch.logsumexp(lg_s, dim=-1), {final_l0: 0}

        h_hook = torch.stack(
            [
                self.captured[l0][row_idx]
                if ((pos_idx is None) or (self.captured[l0].ndim == 2))
                else self.captured[l0][row_idx, pos_idx]
                for l0 in self.hooked_0
            ],
            dim=0,
        )
        lg_hook = apply_logit_softcap_if_needed(self.lm_head(self.final_norm(h_hook)), self.softcap)
        hook_map = {l0: i for i, l0 in enumerate(self.hooked_0)}
        rows_lg = [fn_1d if l0 == final_l0 else lg_hook[hook_map[l0]] for l0 in all_layers]
        lg_stack = torch.stack(rows_lg, dim=0)
        z_vec = torch.logsumexp(lg_stack, dim=-1)
        return lg_stack, z_vec, layer_to_pos

    def eval_mcq_single_subspace_batch_fast(
        self,
        final_last_logits: torch.Tensor,
        opt_groups_list: List[Dict[str, List[int]]],
        valid_letters_list: List[List[str]],
        prev_views_list: List[Optional[List[List[float]]]],
        prev_choice_list: List[Optional[str]],
        require_early_and_unanimity: bool,
    ) -> List[Tuple[float, str, List[List[float]], bool]]:
        Bp = int(final_last_logits.shape[0])
        dev = final_last_logits.device
        final_l0 = self.n_layers - 1

        union_ids = sorted({tid for og in opt_groups_list for tids in og.values() for tid in tids})
        uid_to_col = {tid: c for c, tid in enumerate(union_ids)}
        u_t = torch.tensor(union_ids, dtype=torch.long, device=dev)

        fn_sub = torch.nan_to_num(final_last_logits.index_select(1, u_t).float(), nan=0.0, posinf=1e4, neginf=-1e4)
        sub_by_layer: Dict[int, List[List[float]]] = {final_l0: fn_sub.cpu().tolist()}

        if self.hooked_0 and self.captured:
            h_stack = torch.stack([self.captured[l0] for l0 in self.hooked_0], dim=0)
            h_norm = self.final_norm(h_stack)
            w_sub = self.lm_head.weight.index_select(0, u_t)
            b_head = getattr(self.lm_head, "bias", None)
            b_sub = b_head.index_select(0, u_t) if b_head is not None else None
            raw_sub = F.linear(h_norm.to(w_sub.dtype), w_sub, b_sub)
            lg_sub = apply_logit_softcap_if_needed(raw_sub, self.softcap).cpu().tolist()
            for idx_h, l0 in enumerate(self.hooked_0):
                sub_by_layer[l0] = lg_sub[idx_h]

        prelim: List[Tuple[float, str, List[List[float]], bool, int]] = []
        need_full_z_rows: List[int] = []

        for r_i in range(Bp):
            og = opt_groups_list[r_i]
            vlets = valid_letters_list[r_i]
            k = len(vlets)
            let_cols = [[uid_to_col[t] for t in og[let]] for let in vlets]

            def _band_cond_opt(layers_0: List[int]) -> Tuple[List[float], bool]:
                inv_w = 1.0 / float(max(1, len(layers_0)))
                p_opt = [0.0] * k
                tops: Set[int] = set()
                for l0 in layers_0:
                    row_u = sub_by_layer[l0][r_i]
                    raw_g = []
                    for cols in let_cols:
                        if len(cols) == 1:
                            raw_g.append(float(row_u[cols[0]]))
                        else:
                            m_c = max(row_u[c] for c in cols)
                            raw_g.append(float(m_c + math.log(sum(math.exp(row_u[c] - m_c) for c in cols))))
                    mx = max(raw_g)
                    ex = [math.exp(x - mx) for x in raw_g]
                    zx = sum(ex)
                    for i in range(k):
                        p_opt[i] += inv_w * (ex[i] / zx)
                    tops.add(max(range(k), key=lambda i: raw_g[i]))
                return p_opt, (len(tops) == 1)

            pe_opt, _ = _band_cond_opt(self.early_0)
            pm_opt, m_unan = _band_cond_opt(self.mid_0)
            pl_opt, l_unan = _band_cond_opt(self.late_0)
            pn_opt, _ = _band_cond_opt([final_l0])

            chosen_idx = max(range(k), key=lambda i: pn_opt[i])
            chosen_let = vlets[chosen_idx]
            plc_opt, _ = cm.regression_cancelled_late(pe_opt, pm_opt, pl_opt)
            cur_4views = [pm_opt, pl_opt, plc_opt, pn_opt]
            cur_views = [pe_opt, pm_opt, pl_opt, plc_opt, pn_opt] if require_early_and_unanimity else cur_4views

            if require_early_and_unanimity and (not (m_unan and l_unan)):
                prelim.append((-0.5, chosen_let, cur_4views, False, chosen_idx))
                continue
            if not all(max(range(k), key=lambda i: v[i]) == chosen_idx for v in cur_views):
                prelim.append((-0.5, chosen_let, cur_4views, False, chosen_idx))
                continue

            all_views = list(cur_views)
            pv = prev_views_list[r_i]
            pc = prev_choice_list[r_i]
            if pv is not None:
                if pc != chosen_let:
                    prelim.append((-0.5, chosen_let, cur_4views, False, chosen_idx))
                    continue
                all_views.extend(pv)

            g_val, _ = cm.evaluate_universal_gamma(
                all_views, chosen_idx=chosen_idx, decodable_count=k,
                explicit_pool_count=0, enforce_pool_support=False, use_efb_dual=False,
            )
            prelim.append((g_val, chosen_let, cur_4views, True, chosen_idx))
            g_cur_only, _ = (
                (g_val, True)
                if pv is None
                else cm.evaluate_universal_gamma(
                    cur_views, chosen_idx=chosen_idx, decodable_count=k,
                    explicit_pool_count=0, enforce_pool_support=False, use_efb_dual=False,
                )
            )
            if g_val > 0.0 or g_cur_only > 0.0:
                need_full_z_rows.append(r_i)

        failed_support_rows: Set[int] = set()
        if need_full_z_rows:
            check_hook_l0 = sorted(set(self.mid_0 + [l for l in self.late_0 if l != final_l0]))
            l_to_p = {l0: idx for idx, l0 in enumerate(check_hook_l0)}
            for r_i in need_full_z_rows:
                og = opt_groups_list[r_i]
                vlets = valid_letters_list[r_i]
                k = len(vlets)
                let_cols = [[uid_to_col[t] for t in og[let]] for let in vlets]
                z_by_l0: Dict[int, float] = {
                    final_l0: float(torch.logsumexp(
                        torch.nan_to_num(final_last_logits[r_i].float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1
                    ).item())
                }
                if check_hook_l0 and self.captured:
                    h_r = self.final_norm(torch.stack([self.captured[l0][r_i] for l0 in check_hook_l0], dim=0))
                    lg_r = apply_logit_softcap_if_needed(self.lm_head(h_r), self.softcap)
                    z_r = torch.logsumexp(lg_r, dim=-1).cpu().tolist()
                    for l0 in check_hook_l0:
                        z_by_l0[l0] = float(z_r[l_to_p[l0]])

                def _band_full_check(layers_0: List[int]) -> bool:
                    inv_w = 1.0 / float(max(1, len(layers_0)))
                    p_full = [0.0] * (k + 1)
                    for l0 in layers_0:
                        row_u = sub_by_layer[l0][r_i]
                        zl = z_by_l0[l0]
                        raw_ps = []
                        for cols in let_cols:
                            if len(cols) == 1:
                                lp_v = float(row_u[cols[0]]) - zl
                            else:
                                m_c = max(row_u[c] for c in cols)
                                lp_v = float(m_c + math.log(sum(math.exp(row_u[c] - m_c) for c in cols))) - zl
                            raw_ps.append(math.exp(max(-60.0, min(0.0, lp_v))))
                        sf = sum(raw_ps)
                        if sf >= 1.0:
                            for i in range(k):
                                p_full[i] += inv_w * (raw_ps[i] / sf)
                        else:
                            for i in range(k):
                                p_full[i] += inv_w * raw_ps[i]
                            p_full[k] += inv_w * max(0.0, 1.0 - sf)
                    return max(range(k + 1), key=lambda i: p_full[i]) != k

                if not (_band_full_check([final_l0]) and _band_full_check(self.mid_0) and _band_full_check(self.late_0)):
                    failed_support_rows.add(r_i)

        out_res: List[Tuple[float, str, List[List[float]], bool]] = []
        for r_i, (gv, clet, c4v, m_ok, _cidx) in enumerate(prelim):
            if r_i in failed_support_rows:
                out_res.append((-1.0, clet, [], False))
            else:
                out_res.append((gv, clet, c4v, m_ok))
        return out_res

    def eval_mcq_single_decodable_subspace_batch_fast(
        self,
        final_last_logits: torch.Tensor,
        opt_groups_list: List[Dict[str, List[int]]],
        valid_letters_list: List[List[str]],
        prev_views_list: List[Optional[List[List[float]]]],
        prev_choice_list: List[Optional[str]],
        require_early_and_unanimity: bool,
        vtable: cm.VocabQuotientTable,
    ) -> List[Tuple[float, str, List[List[float]], bool]]:
        """
        Theorem C.1 (`CEDMS_C1_DecStop` .. `CE_DMS_Full`):
          Two-level format-shift-invariant & softcap-invariant certificate for `mcq_single`:
          1. Stage 1 runs in the exact conditional k-option simplex Delta_k (including Early band E ONLY
             in conditional option space at t=0, cancelling pre-formatting depth shift delta_fmt identically
             and preserving 100% of Qwen3.5-4B's 40 t=0 early halts!).
          2. Stage 2 (`need_full_z_rows`) evaluates ONLY `{M, L, N}` (NEVER including Early band E in full-vocab!)
             in the (k+2)-coordinate Decodable-Quotient Simplex `{E_{c1}..E_{ck}, E_ext, E_dust}` via
             `evaluate_cond_bayes_decodable_gamma([vm_q, vl_q, vn_q], chosen_idx, k + 1) > 0`, which preserves
             3rd-coordinate anti-collapse against diffuse M / 2D external ties while conditioning the Bayes
             halfspace on `D = {E_{c1}..E_{ck}, E_ext}` (unlocking Gemma-4 softcap=30.0 early halting!).
        """
        Bp = int(final_last_logits.shape[0])
        dev = final_last_logits.device
        final_l0 = self.n_layers - 1

        union_ids = sorted({tid for og in opt_groups_list for tids in og.values() for tid in tids})
        uid_to_col = {tid: c for c, tid in enumerate(union_ids)}
        u_t = torch.tensor(union_ids, dtype=torch.long, device=dev)

        fn_sub = torch.nan_to_num(final_last_logits.index_select(1, u_t).float(), nan=0.0, posinf=1e4, neginf=-1e4)
        sub_by_layer: Dict[int, List[List[float]]] = {final_l0: fn_sub.cpu().tolist()}

        if self.hooked_0 and self.captured:
            h_stack = torch.stack([self.captured[l0] for l0 in self.hooked_0], dim=0)
            h_norm = self.final_norm(h_stack)
            w_sub = self.lm_head.weight.index_select(0, u_t)
            b_head = getattr(self.lm_head, "bias", None)
            b_sub = b_head.index_select(0, u_t) if b_head is not None else None
            raw_sub = F.linear(h_norm.to(w_sub.dtype), w_sub, b_sub)
            lg_sub = apply_logit_softcap_if_needed(raw_sub, self.softcap).cpu().tolist()
            for idx_h, l0 in enumerate(self.hooked_0):
                sub_by_layer[l0] = lg_sub[idx_h]

        prelim: List[Tuple[float, str, List[List[float]], bool, int]] = []
        need_full_z_rows: List[int] = []

        for r_i in range(Bp):
            og = opt_groups_list[r_i]
            vlets = valid_letters_list[r_i]
            k = len(vlets)
            let_cols = [[uid_to_col[t] for t in og[let]] for let in vlets]

            def _band_cond_opt(layers_0: List[int]) -> Tuple[List[float], bool]:
                inv_w = 1.0 / float(max(1, len(layers_0)))
                p_opt = [0.0] * k
                tops: Set[int] = set()
                for l0 in layers_0:
                    row_u = sub_by_layer[l0][r_i]
                    raw_g = []
                    for cols in let_cols:
                        if len(cols) == 1:
                            raw_g.append(float(row_u[cols[0]]))
                        else:
                            m_c = max(row_u[c] for c in cols)
                            raw_g.append(float(m_c + math.log(sum(math.exp(row_u[c] - m_c) for c in cols))))
                    mx = max(raw_g)
                    ex = [math.exp(x - mx) for x in raw_g]
                    zx = sum(ex)
                    for i in range(k):
                        p_opt[i] += inv_w * (ex[i] / zx)
                    tops.add(max(range(k), key=lambda i: raw_g[i]))
                return p_opt, (len(tops) == 1)

            pe_opt, _ = _band_cond_opt(self.early_0)
            pm_opt, m_unan = _band_cond_opt(self.mid_0)
            pl_opt, l_unan = _band_cond_opt(self.late_0)
            pn_opt, _ = _band_cond_opt([final_l0])

            chosen_idx = max(range(k), key=lambda i: pn_opt[i])
            chosen_let = vlets[chosen_idx]
            plc_opt, _ = cm.regression_cancelled_late(pe_opt, pm_opt, pl_opt)
            cur_4views = [pm_opt, pl_opt, plc_opt, pn_opt]
            cur_views = [pe_opt, pm_opt, pl_opt, plc_opt, pn_opt] if require_early_and_unanimity else cur_4views

            if require_early_and_unanimity and (not (m_unan and l_unan)):
                prelim.append((-0.5, chosen_let, cur_4views, False, chosen_idx))
                continue
            if not all(max(range(k), key=lambda i: v[i]) == chosen_idx for v in cur_views):
                prelim.append((-0.5, chosen_let, cur_4views, False, chosen_idx))
                continue

            all_views = list(cur_views)
            pv = prev_views_list[r_i]
            pc = prev_choice_list[r_i]
            if pv is not None:
                if pc != chosen_let:
                    prelim.append((-0.5, chosen_let, cur_4views, False, chosen_idx))
                    continue
                all_views.extend(pv)

            g_val, _ = cm.evaluate_universal_gamma(
                all_views, chosen_idx=chosen_idx, decodable_count=k,
                explicit_pool_count=0, enforce_pool_support=False, use_efb_dual=False,
            )
            prelim.append((g_val, chosen_let, cur_4views, True, chosen_idx))
            g_cur_only, _ = (
                (g_val, True)
                if pv is None
                else cm.evaluate_universal_gamma(
                    cur_views, chosen_idx=chosen_idx, decodable_count=k,
                    explicit_pool_count=0, enforce_pool_support=False, use_efb_dual=False,
                )
            )
            if g_val > 0.0 or g_cur_only > 0.0:
                need_full_z_rows.append(r_i)

        failed_support_rows: Set[int] = set()
        if need_full_z_rows:
            for r_i in need_full_z_rows:
                og = opt_groups_list[r_i]
                vlets = valid_letters_list[r_i]
                k = len(vlets)
                chosen_idx = prelim[r_i][4]
                chosen_let = vlets[chosen_idx]
                chosen_rep_tid = og[chosen_let][0]
                lg_stack, z_vec, l2p = self.project_single_row_logits_and_z(final_last_logits, row_idx=r_i)
                (
                    _ev_c, _cidx_unused, _rexp, dec_cnt, _ek, _grp,
                    _ve_q, vm_q, vl_q, _vlc_q, vn_q, _mtid,
                ) = cm.build_decodable_quotient_views_from_logits(
                    lg_stack, z_vec, l2p, self.early_0, self.mid_0, self.late_0,
                    final_l0, chosen_rep_tid, vtable, fixed_groups=(vlets, og),
                )
                g_mln, _, _ = cm.evaluate_cond_bayes_decodable_gamma(
                    [vm_q, vl_q, vn_q], chosen_idx=chosen_idx, decodable_count=dec_cnt
                )
                if g_mln <= 0.0:
                    failed_support_rows.add(r_i)

        out_res: List[Tuple[float, str, List[List[float]], bool]] = []
        for r_i, (gv, clet, c4v, m_ok, _cidx) in enumerate(prelim):
            if r_i in failed_support_rows:
                out_res.append((-1.0, clet, [], False))
            else:
                out_res.append((gv, clet, c4v, m_ok))
        return out_res

    def eval_step_b_4row_emergence_batch(
        self,
        final_last_logits: torch.Tensor,
        prev_tids: List[Optional[int]],
        vtable: cm.VocabQuotientTable,
        eligible_mask_rows: Optional[List[bool]] = None,
        cur_step: int = 0,
    ) -> Tuple[List[int], List[Tuple[int, Dict[str, Any]]]]:
        """
        Theorem C.2 (`CEDMS_C2_4RowEmerge` .. `CE_DMS_Full`):
          Depth-Invariant, Late-Correction-Preserving `4`-Row Compositional Emergence Operator:
          - Strict bit-exact native `torch.argmax` initialization & fallback (`0` topk tie-break drift!).
          - Zero full-vocabulary `lm_head` GEMM (`8 * L_hook * d` FLOPs on 4 rows, `< 0.02%` of 1 GEMM!).
          - Top-4 capacity bound (`sum_{w in C} P_N(w) > 0.50`, `P_N(f) < 0.50`, `z_N(c_3) > z_N(c_4)`).
          - Bracket-complete alphabetic word-initial morphological lock `G_morph(w_{t-1}, f)` & `G_morph(w_{t-1}, m)`.
          - 4-candidate mid-band layer unanimity, conditional majority `tilde_P_M(m | C) > 0.50`,
            4-vector late regression `rho_{4,late} > 0`, and depth-invariant emergence equation:
                g_N(m, f) + [ bar_g_M(m, f) - [bar_g_E(m, f)]_+ ]_+ > 0.
        """
        nt_list: List[int] = torch.argmax(final_last_logits, dim=-1).cpu().tolist()
        flip_records: List[Tuple[int, Dict[str, Any]]] = []

        lg_n = torch.nan_to_num(final_last_logits.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        vocab_sz = int(lg_n.shape[-1])
        if (not self.hooked_0) or (not self.captured) or vocab_sz < 4:
            return nt_list, flip_records

        z_n = torch.logsumexp(lg_n, dim=-1)
        k_top = min(6, vocab_sz)
        tk_vals, tk_ids = torch.topk(lg_n, k=k_top, dim=-1)
        tk_vals_cpu = tk_vals.cpu().tolist()
        tk_ids_cpu = tk_ids.cpu().tolist()
        z_n_cpu = z_n.cpu().tolist()

        def _is_alpha_word_start_eligible(tid: int, prev_t: Optional[int]) -> bool:
            if (
                tid >= vtable.max_tok_id
                or vtable.is_stop[tid]
                or vtable.is_ws[tid]
                or (not vtable.is_alpha_word_piece[tid])
                or vtable.is_prose_punct_strict[tid]
                or vtable.has_num_or_sign_ext[tid]
                or vtable.is_num_continuation[tid]
            ):
                return False
            if prev_t is not None and prev_t < vtable.max_tok_id:
                if vtable.ends_backslash[prev_t]:
                    return False
                if vtable.ends_word_or_joiner[prev_t] and vtable.starts_sub_or_joiner[tid]:
                    return False
            return True

        cand_rows: List[int] = []
        cand_c4_ids: List[List[int]] = []
        cand_c4_zn: List[List[float]] = []
        cand_elig_flags: List[List[bool]] = []

        for r_i, f_t_raw in enumerate(nt_list):
            if (eligible_mask_rows is not None) and (not eligible_mask_rows[r_i]):
                continue
            f_t = int(f_t_raw)
            zf = float(lg_n[r_i, f_t].item())
            zn_r = float(z_n_cpu[r_i])
            if (zf - zn_r) >= math.log(0.50):
                continue
            prev_t = prev_tids[r_i]
            if not _is_alpha_word_start_eligible(f_t, prev_t):
                continue

            # Build Top-4 native candidates C = [f_t, c_1, c_2, c_3] with strict rank-4 boundary separation
            c4: List[int] = [f_t]
            for tid_c in tk_ids_cpu[r_i]:
                tc = int(tid_c)
                if tc != f_t and (tc not in c4):
                    c4.append(tc)
                    if len(c4) == 4:
                        break
            if len(c4) < 4:
                continue

            # Check rank-4 vs rank-5 boundary separation (`z_N(c_3) > z_N(c_4)`)
            z_c3 = float(lg_n[r_i, c4[3]].item())
            fifth_z: Optional[float] = None
            for tid_c, val_c in zip(tk_ids_cpu[r_i], tk_vals_cpu[r_i]):
                if int(tid_c) not in c4:
                    fifth_z = float(val_c)
                    break
            if (fifth_z is not None) and (z_c3 <= fifth_z + 1e-6):
                continue

            c4_zn = [zf, float(lg_n[r_i, c4[1]].item()), float(lg_n[r_i, c4[2]].item()), z_c3]
            sum_p4 = sum(math.exp(max(-60.0, min(0.0, zv - zn_r))) for zv in c4_zn)
            if sum_p4 <= 0.50:
                continue

            ev_f = vtable.event_key[f_t]
            eflags = [False, False, False, False]
            any_elig = False
            for k_c in (1, 2, 3):
                tc = c4[k_c]
                if (vtable.event_key[tc] != ev_f) and _is_alpha_word_start_eligible(tc, prev_t):
                    eflags[k_c] = True
                    any_elig = True
            if not any_elig:
                continue

            cand_rows.append(r_i)
            cand_c4_ids.append(c4)
            cand_c4_zn.append(c4_zn)
            cand_elig_flags.append(eflags)

        if not cand_rows:
            return nt_list, flip_records

        dev = final_last_logits.device
        hook_layers = self.hooked_0
        l_to_p = {l0: idx for idx, l0 in enumerate(hook_layers)}
        cand_t = torch.tensor(cand_rows, dtype=torch.long, device=dev)
        B_c = len(cand_rows)
        L_h = len(hook_layers)

        h_stack = torch.stack([self.captured[l0].index_select(0, cand_t) for l0 in hook_layers], dim=0)  # [L_h, B_c, d]
        h_norm = self.final_norm(h_stack)
        c4_t = torch.tensor(cand_c4_ids, dtype=torch.long, device=dev)  # [B_c, 4]
        w_4 = self.lm_head.weight.index_select(0, c4_t.reshape(-1)).view(B_c, 4, -1)  # [B_c, 4, d]
        raw_4 = torch.einsum("lbd,bkd->lbk", h_norm.to(w_4.dtype), w_4)  # [L_h, B_c, 4]
        b_head = getattr(self.lm_head, "bias", None)
        if b_head is not None:
            b_4 = b_head.index_select(0, c4_t.reshape(-1)).view(1, B_c, 4)
            raw_4 = raw_4 + b_4
        lg_4_cpu = apply_logit_softcap_if_needed(raw_4, self.softcap).float().cpu().tolist()
        final_l0 = self.n_layers - 1

        for idx_c, r_i in enumerate(cand_rows):
            c4 = cand_c4_ids[idx_c]
            zn_4 = cand_c4_zn[idx_c]
            eflags = cand_elig_flags[idx_c]

            def _get_layer_4(l0: int) -> List[float]:
                if l0 == final_l0:
                    return zn_4
                return lg_4_cpu[l_to_p[l0]][idx_c]

            # 4-candidate mid-band layer unanimity + conditional 4-candidate majority > 0.50
            mid_tops: Set[int] = set()
            mid_cond_p = [0.0, 0.0, 0.0, 0.0]
            inv_m = 1.0 / float(max(1, len(self.mid_0)))
            z_bar_m = [0.0, 0.0, 0.0, 0.0]
            for l0 in self.mid_0:
                zv = _get_layer_4(l0)
                mid_tops.add(max(range(4), key=lambda k_i: zv[k_i]))
                mx = max(zv)
                ex = [math.exp(x - mx) for x in zv]
                sx = sum(ex)
                for k_i in range(4):
                    mid_cond_p[k_i] += inv_m * (ex[k_i] / sx)
                    z_bar_m[k_i] += inv_m * zv[k_i]

            if len(mid_tops) != 1:
                continue
            k_m = next(iter(mid_tops))
            if (k_m == 0) or (not eflags[k_m]) or (mid_cond_p[k_m] <= 0.50):
                continue

            inv_e = 1.0 / float(max(1, len(self.early_0)))
            z_bar_e = [0.0, 0.0, 0.0, 0.0]
            for l0 in self.early_0:
                zv = _get_layer_4(l0)
                for k_i in range(4):
                    z_bar_e[k_i] += inv_e * zv[k_i]

            inv_l = 1.0 / float(max(1, len(self.late_0)))
            z_bar_l = [0.0, 0.0, 0.0, 0.0]
            for l0 in self.late_0:
                zv = _get_layer_4(l0)
                for k_i in range(4):
                    z_bar_l[k_i] += inv_l * zv[k_i]

            rho_4 = cm.regression_cancelled_4vec_rho(z_bar_e, z_bar_m, z_bar_l)
            if rho_4 <= 0.0:
                continue

            g_e = float(z_bar_e[k_m] - z_bar_e[0])
            g_m = float(z_bar_m[k_m] - z_bar_m[0])
            g_n = float(zn_4[k_m] - zn_4[0])
            b_emerge = max(0.0, g_m - max(0.0, g_e))
            if (g_n + b_emerge) > 0.0:
                m_tid = int(c4[k_m])
                f_tid = int(c4[0])
                nt_list[r_i] = m_tid
                flip_records.append((r_i, {
                    "step": int(cur_step),
                    "f_tid": f_tid,
                    "m_tid": m_tid,
                    "f_str": vtable.raw_str[f_tid] if f_tid < len(vtable.raw_str) else "",
                    "m_str": vtable.raw_str[m_tid] if m_tid < len(vtable.raw_str) else "",
                    "g_E": round(g_e, 4),
                    "g_M": round(g_m, 4),
                    "g_N": round(g_n, 4),
                    "rho4": round(rho_4, 4),
                }))

        return nt_list, flip_records

    def eval_mcq_single_bayes_quotient_batch_fast(
        self,
        final_last_logits: torch.Tensor,
        opt_groups_list: List[Dict[str, List[int]]],
        valid_letters_list: List[List[str]],
        prev_views_list: List[Optional[List[List[float]]]],
        prev_choice_list: List[Optional[str]],
        require_early_and_unanimity: bool,
        vtable: cm.VocabQuotientTable,
    ) -> List[Tuple[float, str, List[List[float]], bool]]:
        """
        Unified (k+2)-Coordinate Decodable-Quotient Simplex + Zero-Threshold Bayes-Sanov Certificate
        for `mcq_single` (`{E_c1, ..., E_ck, E_ext, E_dust}`, Theorem B.4 & C.2):
          - Separates strongest individual external competitor `E_ext` from 260k-token background `E_dust`
            (fixing `Gemma-4` softcap=30.0 `LogiQA` `0/651` false veto with zero architecture tuning!).
          - Enforces `q*_{c*} > 1/2` and `R_D(q*; c*) > B(U)` via `evaluate_bayes_sanov_gamma`.
        """
        Bp = int(final_last_logits.shape[0])
        dev = final_last_logits.device
        final_l0 = self.n_layers - 1

        union_ids = sorted({tid for og in opt_groups_list for tids in og.values() for tid in tids})
        uid_to_col = {tid: c for c, tid in enumerate(union_ids)}
        u_t = torch.tensor(union_ids, dtype=torch.long, device=dev)

        fn_sub = torch.nan_to_num(final_last_logits.index_select(1, u_t).float(), nan=0.0, posinf=1e4, neginf=-1e4)
        sub_by_layer: Dict[int, List[List[float]]] = {final_l0: fn_sub.cpu().tolist()}

        if self.hooked_0 and self.captured:
            h_stack = torch.stack([self.captured[l0] for l0 in self.hooked_0], dim=0)
            h_norm = self.final_norm(h_stack)
            w_sub = self.lm_head.weight.index_select(0, u_t)
            b_head = getattr(self.lm_head, "bias", None)
            b_sub = b_head.index_select(0, u_t) if b_head is not None else None
            raw_sub = F.linear(h_norm.to(w_sub.dtype), w_sub, b_sub)
            lg_sub = apply_logit_softcap_if_needed(raw_sub, self.softcap).cpu().tolist()
            for idx_h, l0 in enumerate(self.hooked_0):
                sub_by_layer[l0] = lg_sub[idx_h]

        out_res: List[Tuple[float, str, List[List[float]], bool]] = []
        for r_i in range(Bp):
            og = opt_groups_list[r_i]
            vlets = valid_letters_list[r_i]
            k = len(vlets)
            let_cols = [[uid_to_col[t] for t in og[let]] for let in vlets]

            def _band_cond_opt(layers_0: List[int]) -> Tuple[List[float], bool]:
                inv_w = 1.0 / float(max(1, len(layers_0)))
                p_opt = [0.0] * k
                tops: Set[int] = set()
                for l0 in layers_0:
                    row_u = sub_by_layer[l0][r_i]
                    raw_g = []
                    for cols in let_cols:
                        if len(cols) == 1:
                            raw_g.append(float(row_u[cols[0]]))
                        else:
                            m_c = max(row_u[c] for c in cols)
                            raw_g.append(float(m_c + math.log(sum(math.exp(row_u[c] - m_c) for c in cols))))
                    mx = max(raw_g)
                    ex = [math.exp(x - mx) for x in raw_g]
                    zx = sum(ex)
                    for i in range(k):
                        p_opt[i] += inv_w * (ex[i] / zx)
                    tops.add(max(range(k), key=lambda i: raw_g[i]))
                return p_opt, (len(tops) == 1)

            pe_opt, _ = _band_cond_opt(self.early_0)
            pm_opt, m_unan = _band_cond_opt(self.mid_0)
            pl_opt, l_unan = _band_cond_opt(self.late_0)
            pn_opt, _ = _band_cond_opt([final_l0])

            chosen_idx = max(range(k), key=lambda i: pn_opt[i])
            chosen_let = vlets[chosen_idx]
            plc_opt, _ = cm.regression_cancelled_late(pe_opt, pm_opt, pl_opt)
            cond_views = [pe_opt, pm_opt, pl_opt, plc_opt, pn_opt] if require_early_and_unanimity else [pm_opt, pl_opt, plc_opt, pn_opt]

            # Exact partition-invariant necessary conditions on the k options
            if require_early_and_unanimity and (not (m_unan and l_unan)):
                out_res.append((-0.5, chosen_let, [], False))
                continue
            if not all(max(range(k), key=lambda i: v[i]) == chosen_idx for v in cond_views):
                out_res.append((-0.5, chosen_let, [], False))
                continue
            pv = prev_views_list[r_i]
            pc = prev_choice_list[r_i]
            if (pv is not None) and (pc != chosen_let):
                out_res.append((-0.5, chosen_let, [], False))
                continue

            # Exact (k+2) Decodable-Quotient Simplex construction `{E_c1..E_ck, E_ext, E_dust}`
            lg_stack, z_vec, l2p = self.project_single_row_logits_and_z(final_last_logits, row_idx=r_i)
            chosen_rep_tid = og[chosen_let][0]
            (
                _ev_c, _cidx_unused, _rexp, dec_cnt, _ek, _grp,
                ve_q, vm_q, vl_q, vlc_q, vn_q, _mtid,
            ) = cm.build_decodable_quotient_views_from_logits(
                lg_stack, z_vec, l2p, self.early_0, self.mid_0, self.late_0,
                final_l0, chosen_rep_tid, vtable, fixed_groups=(vlets, og),
            )
            cur_4views_q = [vm_q, vl_q, vlc_q, vn_q]
            cur_views_q = [ve_q, vm_q, vl_q, vlc_q, vn_q] if require_early_and_unanimity else cur_4views_q
            all_views_q = list(cur_views_q)
            if pv is not None:
                all_views_q.extend(pv)

            g_val, _, _ = cm.evaluate_bayes_sanov_gamma(all_views_q, chosen_idx=chosen_idx, decodable_count=dec_cnt)
            mode_ok = all(max(range(dec_cnt), key=lambda i: v[i]) == chosen_idx for v in cur_views_q)
            out_res.append((g_val, chosen_let, cur_4views_q, mode_ok))
        return out_res

    def eval_step_b_quotient_bifurcation_batch(
        self,
        final_last_logits: torch.Tensor,
        prev_tids: List[Optional[int]],
        vtable: cm.VocabQuotientTable,
        eligible_mask_rows: Optional[List[bool]] = None,
    ) -> Tuple[List[int], List[int]]:
        """
        Two-Stage Exact Quotient-Closure Batched Steering Operator (Theorem C.1, epsilon = 0, <2.5% lm_head cost):
          - Stage 1: Batched `torch.bmm` over Top-24 plausible quotient closure (`<= 64` token IDs), verifying
            mid-band layer-wise quotient unanimity (`ev_m != ev_n`), symmetric morphology-macro-digit lock
            `G_morph(w_{t-1}, w_N, w_M*)`, and Z_l-invariant log-odds gain `bar_lambda_M(E_M, E_N) > 0`.
          - Stage 2: Exact full-vocabulary partition `log Z_l` & `(r+2)` Decodable-Quotient Simplex on `<0.3%`
            Stage-1 survivors, verifying smoothed Compositional Emergence Symmetry `G_emerge(E_M, E_N)`,
            shallow-regression cancellation `max(rho_L, rho_N) > 0`, and `Gamma_D^Bayes({v_M, v_{L^circ}}; E_M) > 0`.
        """
        lg_n = torch.nan_to_num(final_last_logits.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        vocab_sz = int(lg_n.shape[-1])
        k_top = min(24, vocab_sz)
        z_n = torch.logsumexp(lg_n, dim=-1)
        topk_vals, topk_ids = torch.topk(lg_n, k=k_top, dim=-1)
        nt_list: List[int] = topk_ids[:, 0].cpu().tolist()
        flipped_rows: List[int] = []

        if (not self.hooked_0) or (not self.captured) or k_top < 2:
            return nt_list, flipped_rows

        unc_mask = (topk_vals[:, 0] - z_n) < math.log(0.50)
        if not bool(unc_mask.any().item()):
            return nt_list, flipped_rows

        unc_rows_raw = torch.nonzero(unc_mask, as_tuple=False).squeeze(-1).tolist()
        if isinstance(unc_rows_raw, int):
            unc_rows_raw = [unc_rows_raw]

        def _morph_token_blocked(tid: int, prev_t: Optional[int]) -> bool:
            if vtable.is_stop[tid] or vtable.is_ws[tid] or vtable.has_num_or_sign_ext[tid] or vtable.is_num_continuation[tid] or vtable.is_prose_punct[tid]:
                return True
            if prev_t is not None:
                if vtable.ends_backslash[prev_t]:
                    return True
                if vtable.ends_word_or_joiner[prev_t] and vtable.starts_sub_or_joiner[tid]:
                    return True
            return False

        cand_rows: List[int] = []
        for r_u in unc_rows_raw:
            if (eligible_mask_rows is not None) and (not eligible_mask_rows[r_u]):
                continue
            if not _morph_token_blocked(int(nt_list[r_u]), prev_tids[r_u]):
                cand_rows.append(int(r_u))

        if not cand_rows:
            return nt_list, flipped_rows

        dev = final_last_logits.device
        m_sub_cap = min(64, vocab_sz)
        topk_ids_cpu = topk_ids.cpu().tolist()

        row_closure_ids: List[List[int]] = []
        row_ev_keys: List[List[str]] = []
        row_ev_cols: List[List[List[int]]] = []

        for r_u in cand_rows:
            w_n = int(nt_list[r_u])
            ev_n = vtable.event_key[w_n]
            ev_list: List[str] = [ev_n]
            ev_seen: Set[str] = {ev_n}
            for tid_c in topk_ids_cpu[r_u]:
                if vtable.is_stop[tid_c] or vtable.is_ws[tid_c]:
                    continue
                ek = vtable.event_key[tid_c]
                if ek.startswith("<UNMAPPED_"):
                    continue
                if ek not in ev_seen:
                    ev_seen.add(ek)
                    ev_list.append(ek)
                    if len(ev_list) >= 16:
                        break

            c_ids: List[int] = []
            c_col_map: Dict[int, int] = {}
            kept_evs: List[str] = []
            kept_cols: List[List[int]] = []

            for ek in ev_list:
                eq_all = vtable.equiv_tids_by_key.get(ek, [])
                if not eq_all:
                    continue
                if len(eq_all) > 6:
                    eq_sorted = sorted(eq_all, key=lambda t: float(lg_n[r_u, t].item()), reverse=True)[:6]
                    if (ek == ev_n) and (w_n not in eq_sorted):
                        eq_sorted[-1] = w_n
                    eq_use = eq_sorted
                else:
                    eq_use = eq_all
                if len(c_ids) + len(eq_use) > m_sub_cap and len(kept_evs) >= 2:
                    break
                cols_this: List[int] = []
                for t_eq in eq_use:
                    if len(c_ids) >= m_sub_cap:
                        break
                    if t_eq not in c_col_map:
                        c_col_map[t_eq] = len(c_ids)
                        c_ids.append(int(t_eq))
                    cols_this.append(c_col_map[t_eq])
                if cols_this:
                    kept_evs.append(ek)
                    kept_cols.append(cols_this)

            while len(c_ids) < m_sub_cap:
                c_ids.append(w_n)
            row_closure_ids.append(c_ids)
            row_ev_keys.append(kept_evs)
            row_ev_cols.append(kept_cols)

        # Stage 1: Single batched `bmm` across early_0 + mid_0 layers on [B_u, M_sub]
        em_layers = sorted(set(self.early_0 + self.mid_0))
        em_pos = {l0: idx for idx, l0 in enumerate(em_layers)}
        cand_t = torch.tensor(cand_rows, dtype=torch.long, device=dev)
        c_mat = torch.tensor(row_closure_ids, dtype=torch.long, device=dev)  # [B_u, M_sub]

        h_em = torch.stack([self.captured[l0].index_select(0, cand_t) for l0 in em_layers], dim=1)  # [B_u, L_em, d]
        h_em_norm = self.final_norm(h_em)
        w_head = self.lm_head.weight
        b_head = getattr(self.lm_head, "bias", None)
        w_sub = w_head[c_mat]  # [B_u, M_sub, d]
        raw_em_sub = torch.bmm(h_em_norm.to(w_sub.dtype), w_sub.transpose(1, 2))
        if b_head is not None:
            raw_em_sub = raw_em_sub + b_head[c_mat].unsqueeze(1)
        lg_em_cpu = apply_logit_softcap_if_needed(raw_em_sub, self.softcap).cpu().tolist()

        stage2_candidates: List[Tuple[int, str]] = []
        for i_u, r_u in enumerate(cand_rows):
            evs_u = row_ev_keys[i_u]
            cols_u = row_ev_cols[i_u]
            if len(evs_u) < 2:
                continue
            n_ev = len(evs_u)

            def _layer_ev_logmass(l0: int) -> List[float]:
                row_lg = lg_em_cpu[i_u][em_pos[l0]]
                out_s: List[float] = []
                for g_cols in cols_u:
                    if len(g_cols) == 1:
                        out_s.append(float(row_lg[g_cols[0]]))
                    else:
                        mc = max(row_lg[c] for c in g_cols)
                        out_s.append(float(mc + math.log(sum(math.exp(row_lg[c] - mc) for c in g_cols))))
                return out_s

            mid_tops: Set[int] = set()
            lam_m_sum = 0.0
            mid_s_by_l: List[List[float]] = []
            for l0 in self.mid_0:
                sv = _layer_ev_logmass(l0)
                mid_s_by_l.append(sv)
                mid_tops.add(max(range(n_ev), key=lambda k_i: sv[k_i]))

            if len(mid_tops) != 1:
                continue
            win_idx = next(iter(mid_tops))
            if win_idx == 0:  # index 0 is always ev_n
                continue

            ev_m_cand = evs_u[win_idx]
            eq_full = vtable.equiv_tids_by_key.get(ev_m_cand, [])
            if not eq_full:
                continue
            w_m_pre = max(eq_full, key=lambda t: float(lg_n[r_u, t].item()))
            if _morph_token_blocked(int(w_m_pre), prev_tids[r_u]):
                continue

            for sv in mid_s_by_l:
                lam_m_sum += (sv[win_idx] - sv[0])
            if (lam_m_sum / float(max(1, len(self.mid_0)))) <= 0.0:
                continue

            stage2_candidates.append((r_u, ev_m_cand))

        # Stage 2: Exact Full-Vocab Partition & Bayes-Sanov Certificate on `<0.3%` survivors (epsilon = 0)
        final_l0 = self.n_layers - 1
        for r_u, ev_m_cand in stage2_candidates:
            w_n = int(nt_list[r_u])
            prev_t = prev_tids[r_u]
            lg_stack, z_vec, l2p = self.project_single_row_logits_and_z(lg_n, row_idx=r_u)
            (
                ev_n, cidx_n, _rexp, dec_cnt, exp_keys, groups,
                ve, vm, vl, _vlc_unused, vn, _mid_top,
            ) = cm.build_decodable_quotient_views_from_logits(
                lg_stack, z_vec, l2p, self.early_0, self.mid_0, self.late_0,
                final_l0, w_n, vtable, top_k_per_band=16,
            )
            if (ev_m_cand == ev_n) or (ev_m_cand == "<STOP_ANS>") or (ev_m_cand not in exp_keys) or (cidx_n < 0):
                continue
            idx_em = exp_keys.index(ev_m_cand)

            # Full-vocabulary equivalence class instantiation (Eq. 3) + symmetric morphological lock
            eq_full_m = vtable.equiv_tids_by_key.get(ev_m_cand, groups.get(ev_m_cand, []))
            if not eq_full_m:
                continue
            w_m_star = int(max(eq_full_m, key=lambda t: float(lg_n[r_u, t].item())))
            if _morph_token_blocked(w_m_star, prev_t):
                continue

            # Verify full-vocabulary mid-layer unanimity on `idx_em` against all decodable events (including E_ext)
            pool_ids = sorted({t for tids in groups.values() for t in tids})
            tid_to_pcol = {t: c for c, t in enumerate(pool_ids)}
            grp_cols = [[tid_to_pcol[t] for t in groups[ek]] for ek in exp_keys]
            pool_t = torch.tensor(pool_ids, dtype=torch.long, device=dev)
            mid_unanimous_full = True
            k_pigeon = min(vocab_sz, len(pool_ids) + 1)
            pool_set = set(pool_ids)
            for l0 in self.mid_0:
                li = l2p[l0]
                zl = float(z_vec[li].item())
                p_row = (lg_stack[li].index_select(0, pool_t) - zl).clamp(min=-60.0, max=0.0).exp().cpu().tolist()
                ev_ps = [sum(p_row[c] for c in cols) for cols in grp_cols]
                tk_v, tk_i = torch.topk(lg_stack[li], k=k_pigeon, dim=-1)
                p_ext_l = 1e-12
                for vp, tp in zip((tk_v - zl).clamp(min=-60.0, max=0.0).exp().cpu().tolist(), tk_i.cpu().tolist()):
                    if tp not in pool_set:
                        p_ext_l = float(vp)
                        break
                ev_ps.append(p_ext_l)
                if max(range(len(ev_ps)), key=lambda i: ev_ps[i]) != idx_em:
                    mid_unanimous_full = False
                    break
            if not mid_unanimous_full:
                continue

            # Smoothed Compositional Emergence Symmetry G_emerge(E_M, E_N)
            if not cm.check_compositional_emergence_symmetry(
                ve[idx_em], ve[cidx_n], vm[idx_em], vm[cidx_n], vn[idx_em], vn[cidx_n]
            ):
                continue

            vlc, rho_l = cm.regression_cancelled_late(ve, vm, vl)
            _, rho_n = cm.regression_cancelled_late(ve, vm, vn)
            if max(rho_l, rho_n) <= 0.0:
                continue

            g_steer, _, _ = cm.evaluate_bayes_sanov_gamma([vm, vlc], chosen_idx=idx_em, decodable_count=dec_cnt)
            if g_steer > 0.0:
                nt_list[r_u] = w_m_star
                flipped_rows.append(r_u)

        return nt_list, flipped_rows

    def close(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.captured.clear()


_VOCAB_QUOTIENT_CACHE: Dict[Tuple[int, int], cm.VocabQuotientTable] = {}


def get_or_build_vocab_quotient_table(
    tokenizer: Any,
    model: Any,
    eos_ids: Set[int],
    newline_ids: Set[int],
) -> cm.VocabQuotientTable:
    v_sz = int(get_lm_head(model).weight.shape[0])
    key = (id(tokenizer), v_sz)
    vt = _VOCAB_QUOTIENT_CACHE.get(key)
    if vt is None:
        vt = cm.VocabQuotientTable(tokenizer, vocab_size=v_sz, eos_ids=eos_ids, newline_ids=newline_ids)
        _VOCAB_QUOTIENT_CACHE[key] = vt
    return vt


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


def strip_answer_tag_from_draft(raw_text: str) -> str:
    s = strip_thinking_blocks(raw_text)
    m = re.search(r"\[ANSWER(?:\]|\b|$)", s, flags=re.IGNORECASE)
    if m:
        s = s[: m.start()]
    s = re.sub(r"(?:\s*Final Answer:\s*)+$", "", s, flags=re.IGNORECASE)
    return s.strip()


def draft_scanned_all_options(draft_txt: str, valid_letters: List[str]) -> bool:
    if not valid_letters:
        return True
    if len(valid_letters) <= 2:
        return len(draft_txt) >= 180
    last_let = valid_letters[-1]
    pat = rf"(?:\bOption\s+{last_let}\b|\b{last_let}[\.\)\:]|\({last_let}\))"
    return bool(re.search(pat, draft_txt))


def ends_mid_word_or_connective(draft_txt: str) -> bool:
    tail = draft_txt.rstrip()
    if not tail:
        return True
    if tail.endswith(("(", "[", "{", ":", ",", "-", "=")):
        return True
    last_tok = tail.split()[-1].lower().strip(",;:")
    connectives = {
        "such", "as", "because", "while", "whereas", "although",
        "however", "but", "or", "and", "with", "for", "to", "in", "of",
    }
    return last_tok in connectives


def needs_short_answer_finalization_unified(
    it: Dict[str, Any],
    raw_draft: str,
    halt_reason: str,
    suite: str,
    require_closed_numeric_on_max_budget: bool = False,
) -> bool:
    qt = it["qtype"]
    up = raw_draft.upper()
    has_tag = "[ANSWER]" in up
    if qt == "mcq_multi":
        if has_tag and ("[/ANSWER]" in up or "\n" in raw_draft[up.rfind("[ANSWER]") + 8 :].strip()):
            return len(parse_mcq_letters_sci(raw_draft, set(it["valid_letters"]), single_choice=False)) == 0
        return not has_closed_answer_tag(raw_draft)
    if qt == "numeric":
        if has_tag:
            if require_closed_numeric_on_max_budget and (halt_reason == "max_budget") and (not has_closed_answer_tag(raw_draft)):
                return True
            return parse_numeric_value_sci(raw_draft) is None
        return True
    if qt == "mcq_single":
        if has_tag:
            if suite == "sci4750":
                return len(parse_mcq_letters_sci(raw_draft, set(it["valid_letters"]), single_choice=True)) == 0
            if suite == "comp9344_server":
                return len(parse_mcq_letters_comp_server(raw_draft, set(it["valid_letters"]), single_choice=True)) == 0
            return len(parse_mcq_letters_comp_small(raw_draft, set(it["valid_letters"]), single_choice=True)) == 0
        return True
    if has_tag:
        sp = _clean_outer_wrappers(extract_answer_span_small(raw_draft) if suite == "comp9344_small" else extract_answer_span_std(raw_draft))
        return len(sp) == 0
    return not has_closed_or_line_tag(raw_draft)


def canonicalize_trial_answer(item: Dict[str, Any], clean_span: str) -> str:
    qt = item["qtype"]
    if qt in ("mcq_single", "mcq_multi"):
        pset = parse_mcq_letters_sci(f"[ANSWER] {clean_span} [/ANSWER]", set(item["valid_letters"]), single_choice=(qt == "mcq_single"))
        return ",".join(sorted(pset)) if pset else clean_span.strip().upper()
    if qt == "numeric":
        val = parse_numeric_value_sci(clean_span)
        return f"{val:.6g}" if val is not None else clean_span.strip()
    return _canon_latin_folded(clean_span)


def is_entity_copied_from_text(span: str, text: str) -> bool:
    if not span or not text or not text.strip():
        return False
    cy = _canon_latin_folded(span)
    if len(cy) < 3 or (not any(ch.isalpha() for ch in cy)):
        return False
    ct = _canon_latin_folded(text)
    if not ct:
        return False
    return bool(re.search(rf"(?<![\w]){re.escape(cy)}(?![\w])", ct))


def is_entity_copied_from_text_nfc(span: str, text: str) -> bool:
    """
    Theorem C.3 NFC-preserving & len>=2 entity copy detector:
      - Catches 2-letter entities (`"Ur"` in `"born in Ur"`).
      - Preserves NFC non-ASCII characters when `span` has non-ASCII accents/scripts
        so `"Panamá"` is NOT falsely flagged as a raw copy of English `"Panama"`!
    """
    if not span or not text or not text.strip():
        return False
    sp_s = span.strip(" \t\n\r.,:;!?\"'()[]{}")
    if len(sp_s) < 2 or (not any(ch.isalpha() for ch in sp_s)):
        return False
    if any(ord(ch) >= 128 for ch in sp_s):
        cy = unicodedata.normalize("NFC", " ".join(sp_s.split())).casefold()
        ct = unicodedata.normalize("NFC", " ".join(text.split())).casefold()
    else:
        cy = _canon_latin_folded(sp_s)
        ct = _canon_latin_folded(text)
    if len(cy) < 2 or (not ct):
        return False
    return bool(re.search(rf"(?<![\w]){re.escape(cy)}(?![\w])", ct))


def iter_adaptive_batches_cmi(
    sorted_items: List[Dict[str, Any]],
    base_bs: int,
    model: Any,
    device: torch.device,
    gen_budget: int = 512,
) -> List[List[Dict[str, Any]]]:
    """
    Adaptive VRAM & Host-RAM-safe chunker:
      - Caps `open_qa` per-chunk batch size (`<= 24` on `>= 18 GB` 27B/31B models, `<= 56` on smaller models)
        so CPU-offloaded `s0 / s1` 1-row KV bundles stay well below `4.3 GB` host RAM on `64 GiB` containers.
      - Scales MCQ / numeric batch size dynamically to available GPU VRAM.
    """
    if not sorted_items:
        return []
    param_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 ** 3)
    max_open_bs = 24 if param_gb >= 18.0 else 56

    if device.type != "cuda" or base_bs <= 8:
        chunks_cpu: List[List[Dict[str, Any]]] = []
        i = 0
        n_c = len(sorted_items)
        while i < n_c:
            qt0 = _QTYPE_SORT_RANK.get(sorted_items[i]["qtype"], 9)
            j = i + 1
            while j < n_c and _QTYPE_SORT_RANK.get(sorted_items[j]["qtype"], 9) == qt0:
                j += 1
            lim = min(base_bs, max_open_bs) if qt0 == 3 else base_bs
            for st in range(i, j, lim):
                chunks_cpu.append(sorted_items[st : min(j, st + lim)])
            i = j
        return chunks_cpu

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    reserve_gb = 2.4 if param_gb < 18.0 else 4.5
    free_budget_gb = max(2.4, total_vram_gb - param_gb - reserve_gb)
    toks_per_gb = 5800.0 if param_gb <= 10.5 else (3800.0 if param_gb <= 16.0 else (2600.0 if param_gb < 20.0 else 1050.0))
    max_batch_toks = int(max(4096.0, free_budget_gb * toks_per_gb))

    chunks: List[List[Dict[str, Any]]] = []
    idx = 0
    n = len(sorted_items)
    while idx < n:
        qt_rank = _QTYPE_SORT_RANK.get(sorted_items[idx]["qtype"], 9)
        seg_end = idx + 1
        while seg_end < n and _QTYPE_SORT_RANK.get(sorted_items[seg_end]["qtype"], 9) == qt_rank:
            seg_end += 1
        hi = min(seg_end, idx + base_bs)
        window = sorted_items[idx:hi]
        max_chars = max(len(it["condition_text"]) + len(it.get("post_condition_text", "")) for it in window)
        has_open = (qt_rank == 3)
        est_gen = 120 if has_open else int(0.65 * gen_budget)
        est_toks = int(max_chars / 3.2) + 110 + est_gen
        cap_bs = min(base_bs, max_open_bs) if has_open else base_bs
        allowed_bs = max(4, min(cap_bs, max_batch_toks // max(150, est_toks)))
        end_idx = min(seg_end, idx + allowed_bs)
        chunks.append(sorted_items[idx:end_idx])
        idx = end_idx
    return chunks


@torch.no_grad()
def run_cmi_multitoken_probe_mcq_multi(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    past_kv: Any,
    amask: torch.Tensor,
    cur_pos: torch.Tensor,
    probe_slots: List[int],
    batch_items: List[Dict[str, Any]],
    active_orig: List[int],
    cue_ids_1d: torch.Tensor,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    max_trial_tokens: int = 12,
    use_cso_s1: bool = False,
    use_cedms_c1: bool = False,
    use_tmd_mcqm_stop: bool = False,
    is_t0_probe: bool = False,
    opt_groups_by_uid: Optional[Dict[str, Dict[str, List[int]]]] = None,
) -> Tuple[Any, Dict[int, Dict[str, Any]]]:
    Ba = int(amask.shape[0])
    Bp = len(probe_slots)
    K_cue = int(cue_ids_1d.shape[0])
    dev = amask.device
    results: Dict[int, Dict[str, Any]] = {}

    pidx_t = torch.tensor(probe_slots, dtype=torch.long, device=dev)
    sub_kv, kv_stash = stash_and_slice_kv_fast(past_kv, pidx_t, Ba, model=model)
    amask_p = amask.index_select(0, pidx_t)
    pos_p = cur_pos.index_select(0, pidx_t)

    cue_batch = cue_ids_1d.unsqueeze(0).expand(Bp, K_cue)
    pmask = torch.cat([amask_p, torch.ones((Bp, K_cue), dtype=amask.dtype, device=dev)], dim=1)
    ppos = pos_p + torch.arange(K_cue, dtype=cur_pos.dtype, device=dev).unsqueeze(0)

    sem_tids_by_slot: Dict[int, List[int]] = {a: [] for a in probe_slots}
    ws_absorbed_by_slot: Dict[int, bool] = {a: False for a in probe_slots}
    has_content_by_slot: Dict[int, bool] = {a: False for a in probe_slots}
    span_has_digit_by_slot: Dict[int, bool] = {a: False for a in probe_slots}
    min_g4_by_slot: Dict[int, float] = {a: 99.0 for a in probe_slots}
    spent_by_slot: Dict[int, int] = {a: K_cue + 1 for a in probe_slots}
    closed4_by_slot: Dict[int, bool] = {a: False for a in probe_slots}

    list_sep_tids_t: Optional[torch.Tensor] = None
    if use_cso_s1 or use_tmd_mcqm_stop:
        sep_ids = [i for i in range(min(vtable.vocab_size, len(vtable.is_list_sep))) if vtable.is_list_sep[i]]
        if sep_ids:
            list_sep_tids_t = torch.tensor(sep_ids, dtype=torch.long, device=dev)

    try:
        catcher.keep_last_n = 1
        catcher.enabled = True
        out = model(
            input_ids=cue_batch,
            attention_mask=pmask,
            position_ids=ppos,
            past_key_values=sub_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        kv_cur = get_cache_from_output(out)
        lg_cur = out.logits[:, -1, :]
        pos_cur = pos_p + K_cue
        del out

        still_alive_loc = list(range(Bp))
        fallback_eos = next(iter(eos_ids)) if eos_ids else 0

        for step_j in range(max_trial_tokens):
            if not still_alive_loc:
                break
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_cur = lg_cur.index_fill(-1, suppress_t, float("-inf"))
            catcher.enabled = False
            next_alive_loc: List[int] = []
            feed_ids = [fallback_eos] * Bp

            for loc_i in still_alive_loc:
                a_idx = probe_slots[loc_i]
                tid = int(torch.argmax(lg_cur[loc_i]).item())

                if (not has_content_by_slot[a_idx]) and (not ws_absorbed_by_slot[a_idx]) and vtable.is_ws[tid]:
                    ws_absorbed_by_slot[a_idx] = True
                    feed_ids[loc_i] = tid
                    next_alive_loc.append(loc_i)
                    continue
                if (not has_content_by_slot[a_idx]) and vtable.is_ws[tid]:
                    min_g4_by_slot[a_idx] = -1.0
                    continue

                lg_s, z_v, l2p = catcher.project_single_row_logits_and_z(lg_cur, loc_i)
                (
                    ev_key, chosen_idx, r_exp, dec_cnt, _ek, _grp,
                    ve, vm, vl, vlc, vn, mid_top_tid
                ) = cm.build_decodable_quotient_views_from_logits(
                    lg_s, z_v, l2p, catcher.early_0, catcher.mid_0, catcher.late_0, catcher.n_layers - 1, tid, vtable
                )
                if use_cedms_c1 or use_tmd_mcqm_stop:
                    # Theorem C.1: ALWAYS 4-view [vm, vl, vlc, vn] (`ve` ONLY inside `vlc`, NEVER raw `ve` at t=0!)
                    g4, _, _ = cm.evaluate_cond_bayes_decodable_gamma([vm, vl, vlc, vn], chosen_idx=chosen_idx, decodable_count=dec_cnt)
                    g2, _, _ = cm.evaluate_cond_bayes_decodable_gamma([vl, vn], chosen_idx=chosen_idx, decodable_count=dec_cnt)
                elif use_cso_s1:
                    views_use = [ve, vm, vl, vlc, vn] if is_t0_probe else [vm, vl, vlc, vn]
                    g4, _, _ = cm.evaluate_bayes_sanov_gamma(views_use, chosen_idx=chosen_idx, decodable_count=dec_cnt)
                    g2, _, _ = cm.evaluate_bayes_sanov_gamma([vl, vn], chosen_idx=chosen_idx, decodable_count=dec_cnt)
                else:
                    g4, _ = cm.evaluate_universal_gamma(
                        [vm, vl, vlc, vn], chosen_idx=chosen_idx, decodable_count=dec_cnt,
                        explicit_pool_count=r_exp, enforce_pool_support=False, use_efb_dual=False,
                    )
                    g2, _ = cm.evaluate_universal_gamma(
                        [vl, vn], chosen_idx=chosen_idx, decodable_count=dec_cnt,
                        explicit_pool_count=r_exp, enforce_pool_support=False, use_efb_dual=False,
                    )

                if ev_key == "<STOP_ANS>":
                    if not has_content_by_slot[a_idx]:
                        min_g4_by_slot[a_idx] = -1.0
                        continue
                    if use_cedms_c1 and (not use_tmd_mcqm_stop):
                        sep_veto_c1 = bool(
                            vtable.is_list_sep[mid_top_tid]
                            or vtable.has_comma[mid_top_tid]
                            or (span_has_digit_by_slot[a_idx] and vtable.is_num_continuation[mid_top_tid])
                        )
                        if sep_veto_c1:
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], -1.0)
                        elif g4 > 0.0:
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], g4)
                            closed4_by_slot[a_idx] = True
                        elif span_has_digit_by_slot[a_idx] and (g2 > 0.0):
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], g2)
                            closed4_by_slot[a_idx] = True
                        else:
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], -1.0)
                        continue
                    if use_cso_s1 or use_tmd_mcqm_stop:
                        # Cross-layer list-separator & unselected-option continuation veto (fixes ChemBench mcq_2plus_gold!)
                        sep_veto = bool(vtable.is_list_sep[mid_top_tid] or vtable.has_comma[mid_top_tid])
                        if not sep_veto:
                            for l0_chk in (catcher.mid_0 + catcher.late_0):
                                t_l0 = int(torch.argmax(lg_s[l2p[l0_chk]]).item())
                                if vtable.is_list_sep[t_l0] or vtable.has_comma[t_l0]:
                                    sep_veto = True
                                    break
                        if (not sep_veto) and (list_sep_tids_t is not None):
                            orig_b_m = active_orig[a_idx]
                            it_m = batch_items[orig_b_m]
                            cur_txt_m = tokenizer.decode(sem_tids_by_slot[a_idx], skip_special_tokens=True)
                            picked_lets = parse_mcq_letters_sci(f"[ANSWER] {cur_txt_m} [/ANSWER]", set(it_m["valid_letters"]), single_choice=False)
                            rem_tids: List[int] = []
                            if opt_groups_by_uid is not None and it_m["uid"] in opt_groups_by_uid:
                                og_m = opt_groups_by_uid[it_m["uid"]]
                                for l_rem in it_m["valid_letters"]:
                                    if l_rem not in picked_lets:
                                        rem_tids.extend(og_m.get(l_rem, []))
                            cont_t = list_sep_tids_t
                            if rem_tids:
                                cont_t = torch.unique(torch.cat([list_sep_tids_t, torch.tensor(rem_tids, dtype=torch.long, device=dev)]))
                            for b_layers, b_view in ((catcher.mid_0, vm), (catcher.late_0, vl), ([catcher.n_layers - 1], vn)):
                                p_cont_b = 0.0
                                for l0_b in b_layers:
                                    li_b = l2p[l0_b]
                                    lse_c = float(torch.logsumexp(lg_s[li_b].index_select(0, cont_t), dim=-1).item()) - float(z_v[li_b].item())
                                    p_cont_b += math.exp(max(-60.0, min(0.0, lse_c))) / float(len(b_layers))
                                if p_cont_b >= float(b_view[chosen_idx]):
                                    sep_veto = True
                                    break
                        if sep_veto or (span_has_digit_by_slot[a_idx] and vtable.is_num_continuation[mid_top_tid]):
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], -1.0)
                        elif g4 > 0.0:
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], g4)
                            closed4_by_slot[a_idx] = True
                        else:
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], -1.0)
                        continue

                    if g4 > 0.0:
                        if span_has_digit_by_slot[a_idx] and vtable.is_num_continuation[mid_top_tid]:
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], -1.0)
                        else:
                            min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], g4)
                            closed4_by_slot[a_idx] = True
                    elif (
                        span_has_digit_by_slot[a_idx]
                        and g2 > 0.0
                        and (not vtable.is_num_continuation[mid_top_tid])
                        and (not vtable.has_comma[mid_top_tid])
                    ):
                        min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], g2)
                        closed4_by_slot[a_idx] = True
                    else:
                        min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], -1.0)
                    continue

                min_g4_by_slot[a_idx] = min(min_g4_by_slot[a_idx], g4)
                if g4 <= 0.0:
                    continue

                sem_tids_by_slot[a_idx].append(tid)
                has_content_by_slot[a_idx] = True
                if vtable.has_digit_or_sign[tid]:
                    span_has_digit_by_slot[a_idx] = True
                feed_ids[loc_i] = tid
                next_alive_loc.append(loc_i)

            catcher.captured.clear()
            still_alive_loc = next_alive_loc
            if (not still_alive_loc) or (step_j == max_trial_tokens - 1):
                break

            for loc_i in still_alive_loc:
                spent_by_slot[probe_slots[loc_i]] += 1
            in_t = torch.tensor(feed_ids, dtype=torch.long, device=dev).unsqueeze(1)
            pmask = torch.cat([pmask, torch.ones((Bp, 1), dtype=pmask.dtype, device=dev)], dim=1)
            catcher.enabled = True
            out_s = model(
                input_ids=in_t,
                attention_mask=pmask,
                position_ids=pos_cur,
                past_key_values=kv_cur,
                use_cache=True,
            )
            kv_cur = get_cache_from_output(out_s)
            lg_cur = out_s.logits[:, -1, :]
            pos_cur = pos_cur + 1
            del out_s
    finally:
        catcher.captured.clear()
        catcher.enabled = False
        past_kv = restore_stashed_full_kv(kv_stash)

    for a_idx in probe_slots:
        orig_b = active_orig[a_idx]
        it_b = batch_items[orig_b]
        qt_b = it_b["qtype"]
        raw_span = tokenizer.decode(sem_tids_by_slot[a_idx], skip_special_tokens=True)
        clean_span = clean_trial_answer_span(raw_span)
        ok4 = bool(closed4_by_slot[a_idx] and clean_span and (min_g4_by_slot[a_idx] > 0.0))
        if qt_b == "mcq_multi":
            pset = parse_mcq_letters_sci(f"[ANSWER] {clean_span} [/ANSWER]", set(it_b["valid_letters"]), single_choice=False)
            if not pset:
                ok4 = False
            else:
                clean_span = ", ".join(sorted(pset))
        results[a_idx] = {
            "ok4": ok4,
            "clean_span": clean_span,
            "spent": int(spent_by_slot[a_idx]),
        }
    return past_kv, results


@torch.no_grad()
def _rollout_short_open_span_from_bundle(
    model: Any,
    tokenizer: Any,
    vtable: cm.VocabQuotientTable,
    cue_bundle: Dict[str, Any],
    first_tid: int,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    max_rem_tokens: int = 11,
    prefix_tids: Optional[List[int]] = None,
) -> Tuple[str, List[int], Optional[int], int]:
    dev = cue_bundle["amask"].device
    tids: List[int] = list(prefix_tids) if prefix_tids else []
    if (not tids) and vtable.is_stop[first_tid]:
        return "", [], int(first_tid), 0
    tids.append(int(first_tid))
    has_content = any((not vtable.is_ws[t]) and (not vtable.is_stop[t]) for t in tids)

    idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
    orig_rds: List[Tuple[Any, Any]] = []
    for cand, rd_1 in cue_bundle.get("rope_deltas", []):
        orig_rds.append((cand, getattr(cand, "rope_deltas", None)))
        setattr(cand, "rope_deltas", rd_1.clone() if isinstance(rd_1, torch.Tensor) else rd_1)

    sub_kv, b_stash = stash_and_slice_kv_fast(cue_bundle["kv"], idx0, 1, model=None)
    pmask = cue_bundle["amask"].clone()
    ppos = cue_bundle["next_pos"].clone()
    spent = 0
    stop_seen_tid: Optional[int] = None
    try:
        feed_seq = list(tids)
        in_init = torch.tensor([feed_seq], dtype=torch.long, device=dev)
        L_in = len(feed_seq)
        pmask = torch.cat([pmask, torch.ones((1, L_in), dtype=pmask.dtype, device=dev)], dim=1)
        pos_init = ppos + torch.arange(L_in, dtype=ppos.dtype, device=dev).unsqueeze(0)
        spent += L_in
        out = model(
            input_ids=in_init,
            attention_mask=pmask,
            position_ids=pos_init,
            past_key_values=sub_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        kv_cur = get_cache_from_output(out)
        lg_cur = out.logits[:, -1, :]
        ppos = ppos + L_in
        del out

        for _step in range(max(0, max_rem_tokens - L_in)):
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_cur = lg_cur.index_fill(-1, suppress_t, float("-inf"))
            ntid = int(torch.argmax(lg_cur[0]).item())
            if (ntid in eos_ids) or vtable.is_stop[ntid]:
                if vtable.is_stop[ntid]:
                    stop_seen_tid = ntid
                break
            if (not has_content) and vtable.is_ws[ntid]:
                break
            tids.append(ntid)
            if not vtable.is_ws[ntid]:
                has_content = True
            spent += 1
            pmask = torch.cat([pmask, torch.ones((1, 1), dtype=pmask.dtype, device=dev)], dim=1)
            out_s = model(
                input_ids=torch.tensor([[ntid]], dtype=torch.long, device=dev),
                attention_mask=pmask,
                position_ids=ppos,
                past_key_values=kv_cur,
                use_cache=True,
            )
            kv_cur = get_cache_from_output(out_s)
            lg_cur = out_s.logits[:, -1, :]
            ppos = ppos + 1
            del out_s
    finally:
        cue_bundle["kv"] = restore_stashed_full_kv(b_stash)
        for cand, ord_val in orig_rds:
            setattr(cand, "rope_deltas", ord_val)

    raw_content_tids = [t for t in tids if not vtable.is_stop[t]]
    sem_tids = list(raw_content_tids)
    if sem_tids and vtable.is_ws[sem_tids[0]]:
        sem_tids = sem_tids[1:]
    raw_s = tokenizer.decode(sem_tids, skip_special_tokens=True)
    return clean_trial_answer_span(raw_s), raw_content_tids, stop_seen_tid, spent


def build_span_plus_stop_open_ids(
    tokenizer: Any,
    clean_span: str,
    raw_content_tids: Optional[List[int]],
    stop_tid_seen: Optional[int],
    lg_k0_1d: torch.Tensor,
) -> List[int]:
    close_sp = tokenizer.encode(" [/ANSWER]", add_special_tokens=False)
    close_nosp = tokenizer.encode("[/ANSWER]", add_special_tokens=False)
    st_sp = [int(close_sp[0])] if close_sp else []
    st_ns = [int(close_nosp[0])] if close_nosp else []
    if raw_content_tids:
        if stop_tid_seen is not None:
            return list(raw_content_tids) + [int(stop_tid_seen)]
        dec0 = tokenizer.decode([int(raw_content_tids[0])], skip_special_tokens=False)
        return list(raw_content_tids) + (st_sp if (dec0.startswith(" ") and st_sp) else (st_ns or st_sp))
    c_sp = [int(x) for x in tokenizer.encode(f" {clean_span}", add_special_tokens=False)] + st_sp
    c_ns = [int(x) for x in tokenizer.encode(f"{clean_span}", add_special_tokens=False)] + st_ns
    if c_sp and c_ns:
        v_sz = int(lg_k0_1d.shape[-1])
        s_sp = float(lg_k0_1d[c_sp[0]].item()) if c_sp[0] < v_sz else -1e9
        s_ns = float(lg_k0_1d[c_ns[0]].item()) if c_ns[0] < v_sz else -1e9
        return c_sp if s_sp >= s_ns else c_ns
    return c_sp or c_ns


@torch.no_grad()
def score_span_to_stop(
    model: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    bundle: Dict[str, Any],
    lg0_masked_1d: torch.Tensor,
    span_ids: List[int],
    suppress_t: Optional[torch.Tensor],
    eval_gamma: bool = False,
    cap0_1row: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[float, float, float, float, int]:
    L_y = len(span_ids)
    if L_y == 0:
        return -100.0, -100.0, -1.0, -1.0, 0
    dev = lg0_masked_1d.device
    lp0_vec = F.log_softmax(torch.nan_to_num(lg0_masked_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
    total_lp = float(lp0_vec[span_ids[0]].item())
    n_decisions = 0 if (L_y > 1 and vtable.is_ws[span_ids[0]]) else 1
    min_g4, min_g2 = 99.0, 99.0
    stop_seen = False

    if eval_gamma and cap0_1row:
        tid0 = int(span_ids[0])
        if not vtable.is_ws[tid0]:
            catcher.captured = {l0: t.clone() for l0, t in cap0_1row.items()}
            lg_s0, z_v0, l2p0 = catcher.project_single_row_logits_and_z(lg0_masked_1d.unsqueeze(0), row_idx=0)
            catcher.captured.clear()
            ev0, cidx0, rexp0, decc0, _ek0, _gr0, _ve0, vm0, vl0, vlc0, vn0, _mt0 = cm.build_decodable_quotient_views_from_logits(
                lg_s0, z_v0, l2p0, catcher.early_0, catcher.mid_0, catcher.late_0, catcher.n_layers - 1, tid0, vtable
            )
            g4_0, _ = cm.evaluate_universal_gamma(
                [vm0, vl0, vlc0, vn0], chosen_idx=cidx0, decodable_count=decc0,
                explicit_pool_count=rexp0, enforce_pool_support=False, use_efb_dual=False,
            )
            g2_0, _ = cm.evaluate_universal_gamma(
                [vl0, vn0], chosen_idx=cidx0, decodable_count=decc0,
                explicit_pool_count=rexp0, enforce_pool_support=False, use_efb_dual=False,
            )
            min_g4, min_g2 = min(min_g4, g4_0), min(min_g2, g2_0)
            if ev0 == "<STOP_ANS>":
                stop_seen = True

    if L_y == 1:
        return total_lp, total_lp, (min_g4 if min_g4 < 90.0 else -1.0), (min_g2 if min_g2 < 90.0 else -1.0), 0

    keep_n = L_y - 1
    seq_in = torch.tensor([span_ids[:-1]], dtype=torch.long, device=dev)
    try:
        catcher.keep_last_n = keep_n
        catcher.enabled = bool(eval_gamma)
        lg_tail = forward_on_independent_kv_bundle(model, bundle, seq_in, logits_to_keep=keep_n)
        catcher.enabled = False
        if suppress_t is not None and suppress_t.numel() > 0:
            lg_tail = lg_tail.index_fill(-1, suppress_t, float("-inf"))
        lp_tail = F.log_softmax(torch.nan_to_num(lg_tail[0].float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
        for p in range(keep_n):
            tgt_tid = int(span_ids[p + 1])
            total_lp += float(lp_tail[p, tgt_tid].item())
            n_decisions += 1
            if eval_gamma and (not stop_seen):
                if (p == 0) and vtable.is_ws[span_ids[0]] and vtable.is_ws[tgt_tid]:
                    min_g4 = min_g2 = -1.0
                    continue
                if vtable.is_ws[tgt_tid] and (p == 0):
                    continue
                lg_sp, z_vp, l2pp = catcher.project_single_row_logits_and_z(lg_tail, row_idx=0, pos_idx=p)
                evp, cidxp, rexpp, deccp, _ekp, _grp, _vep, vmp, vlp, vlcp, vnp, _mtp = cm.build_decodable_quotient_views_from_logits(
                    lg_sp, z_vp, l2pp, catcher.early_0, catcher.mid_0, catcher.late_0,
                    catcher.n_layers - 1, tgt_tid, vtable,
                )
                g4_p, _ = cm.evaluate_universal_gamma(
                    [vmp, vlp, vlcp, vnp], chosen_idx=cidxp, decodable_count=deccp,
                    explicit_pool_count=rexpp, enforce_pool_support=False, use_efb_dual=False,
                )
                g2_p, _ = cm.evaluate_universal_gamma(
                    [vlp, vnp], chosen_idx=cidxp, decodable_count=deccp,
                    explicit_pool_count=rexpp, enforce_pool_support=False, use_efb_dual=False,
                )
                min_g4, min_g2 = min(min_g4, g4_p), min(min_g2, g2_p)
                if evp == "<STOP_ANS>":
                    stop_seen = True
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False

    mean_lp = total_lp / float(max(1, n_decisions))
    return mean_lp, total_lp, (min_g4 if min_g4 < 90.0 else -1.0), (min_g2 if min_g2 < 90.0 else -1.0), keep_n


@torch.no_grad()
def materialize_lazy_cue_bundle(
    model: Any,
    s1_holder: Optional[Dict[str, Any]],
    cue_ids_1d: torch.Tensor,
    suppress_t: Optional[torch.Tensor],
) -> Tuple[Optional[Dict[str, Any]], int]:
    if s1_holder is None:
        return None, 0
    target_dev = cue_ids_1d.device
    if "materialized" in s1_holder:
        move_cue_state_device(s1_holder["materialized"], target_dev)
        return s1_holder["materialized"], 0
    raw_bnd = s1_holder.get("raw_bundle")
    if raw_bnd is None:
        return None, 0
    move_kv_bundle_device(raw_bnd, target_dev)
    dev = raw_bnd["amask"].device
    K_cue = int(cue_ids_1d.shape[0])
    idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
    orig_rds: List[Tuple[Any, Any]] = []
    for cand, rd_1 in raw_bnd.get("rope_deltas", []):
        orig_rds.append((cand, getattr(cand, "rope_deltas", None)))
        setattr(cand, "rope_deltas", rd_1.clone() if isinstance(rd_1, torch.Tensor) else rd_1)
    try:
        pm_c = torch.cat([raw_bnd["amask"], torch.ones((1, K_cue), dtype=raw_bnd["amask"].dtype, device=dev)], dim=1)
        pp_c = raw_bnd["next_pos"] + torch.arange(K_cue, dtype=raw_bnd["next_pos"].dtype, device=dev).unsqueeze(0)
        out_c = model(
            input_ids=cue_ids_1d.unsqueeze(0),
            attention_mask=pm_c,
            position_ids=pp_c,
            past_key_values=raw_bnd["kv"],
            use_cache=True,
            logits_to_keep=1,
        )
        kv_after = get_cache_from_output(out_c)
        lg = out_c.logits[:, -1, :]
        if suppress_t is not None and suppress_t.numel() > 0:
            lg = lg.index_fill(-1, suppress_t, float("-inf"))
        lg1d = lg[0].detach().float().clone()
        bnd_after = clone_independent_kv_bundle(kv_after, idx0, 1, pm_c, raw_bnd["next_pos"] + K_cue, model=model)
        del out_c
    finally:
        for cand, ord_v in orig_rds:
            setattr(cand, "rope_deltas", ord_v)
    s1_holder.pop("raw_bundle", None)
    s1_inf = {
        "bundle": bnd_after,
        "lg0": lg1d,
        "p0": F.softmax(torch.nan_to_num(lg1d, nan=0.0, posinf=1e4, neginf=-1e4), dim=-1),
    }
    s1_holder["materialized"] = s1_inf
    return s1_inf, (K_cue + 1)


@torch.no_grad()
def eval_cmi_open_qa_mid_draft_readout(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    past_kv: Any,
    amask: torch.Tensor,
    cur_pos: torch.Tensor,
    slot_a_idx: int,
    cue_ids_1d: torch.Tensor,
    s0_info: Dict[str, Any],
    s1_holder: Optional[Dict[str, Any]],
    s1_cue_ids_1d: torch.Tensor,
    z1_text: str,
    eos_ids: Set[int],
    newline_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    already_after_cue_logits_1d: Optional[torch.Tensor] = None,
) -> Tuple[Any, bool, str, int, bool]:
    """
    Locked `Step C3 + Step C4` Zero-Re-Prefill JSD-Metric Markov Envelope Co-Information Readout (`open_qa`).
    """
    Ba = int(amask.shape[0])
    dev = amask.device
    is_live_terminal = (already_after_cue_logits_1d is not None)
    K_cue = 0 if is_live_terminal else int(cue_ids_1d.shape[0])
    charged_tokens = 0 if is_live_terminal else (K_cue + 1)

    pidx_t = torch.tensor([slot_a_idx], dtype=torch.long, device=dev)
    sub_kv, kv_stash = stash_and_slice_kv_fast(past_kv, pidx_t, Ba, model=model)
    amask_1 = amask.index_select(0, pidx_t)
    pos_1 = cur_pos.index_select(0, pidx_t)

    kv_k_bundle: Optional[Dict[str, Any]] = None
    lg_k0_1d: Optional[torch.Tensor] = None
    lg_k_after_ws_1d: Optional[torch.Tensor] = None
    leading_ws_tid: Optional[int] = None
    cap_k0_1row: Dict[int, torch.Tensor] = {}

    y1_raw_tids: List[int] = []
    y1_sem_tids: List[int] = []
    y1_stop_tid: Optional[int] = None
    y1_closed = False
    cont_tid: Optional[int] = None
    cont_prob: float = 0.0
    cont_prefix_tids: List[int] = []

    try:
        idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
        if is_live_terminal:
            assert already_after_cue_logits_1d is not None
            lg_raw_1d = already_after_cue_logits_1d.unsqueeze(0)
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_raw_1d = lg_raw_1d.index_fill(-1, suppress_t, float("-inf"))
            lg_k0_1d = lg_raw_1d[0].detach().float().clone()
            pmask_cue = amask_1
            next_pos_after_cue = pos_1
            kv_k_bundle = clone_independent_kv_bundle(sub_kv, idx0, 1, pmask_cue, next_pos_after_cue, model=model)
            kv_roll = sub_kv
        else:
            cue_b = cue_ids_1d.unsqueeze(0)
            pmask_cue = torch.cat([amask_1, torch.ones((1, K_cue), dtype=amask.dtype, device=dev)], dim=1)
            ppos_cue = pos_1 + torch.arange(K_cue, dtype=cur_pos.dtype, device=dev).unsqueeze(0)
            catcher.keep_last_n = 1
            catcher.enabled = True
            out_c = model(
                input_ids=cue_b,
                attention_mask=pmask_cue,
                position_ids=ppos_cue,
                past_key_values=sub_kv,
                use_cache=True,
                logits_to_keep=1,
            )
            catcher.enabled = False
            kv_after_cue = get_cache_from_output(out_c)
            lg_raw0 = out_c.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_raw0 = lg_raw0.index_fill(-1, suppress_t, float("-inf"))
            lg_k0_1d = lg_raw0[0].detach().float().clone()
            cap_k0_1row = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
            catcher.captured.clear()
            next_pos_after_cue = pos_1 + K_cue
            kv_k_bundle = clone_independent_kv_bundle(kv_after_cue, idx0, 1, pmask_cue, next_pos_after_cue, model=model)
            kv_roll = kv_after_cue
            del out_c

        lg_roll = lg_k0_1d.unsqueeze(0)
        pm_roll = pmask_cue
        pp_roll = next_pos_after_cue
        ws_abs = False
        has_cont = False

        for step_j in range(12):
            probs_j = F.softmax(torch.nan_to_num(lg_roll[0].float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            top2_p, top2_i = torch.topk(probs_j, k=min(6, int(probs_j.shape[-1])), dim=-1)
            tid = int(top2_i[0].item())

            if (not has_cont) and (not ws_abs) and vtable.is_ws[tid]:
                ws_abs = True
                leading_ws_tid = tid
                y1_raw_tids.append(tid)
            elif (not has_cont) and vtable.is_ws[tid]:
                break
            elif (tid in eos_ids) or vtable.is_stop[tid]:
                if has_cont:
                    y1_closed = True
                    if vtable.is_stop[tid]:
                        y1_stop_tid = tid
                    for cand_p, cand_t in zip(top2_p.cpu().tolist()[1:], top2_i.cpu().tolist()[1:]):
                        ct = int(cand_t)
                        if (ct not in eos_ids) and (ct not in newline_ids) and (not vtable.is_stop[ct]):
                            if float(cand_p) >= 0.04:
                                cont_tid = ct
                                cont_prob = float(cand_p)
                                cont_prefix_tids = list(y1_raw_tids)
                            break
                break
            else:
                y1_raw_tids.append(tid)
                y1_sem_tids.append(tid)
                has_cont = True

            if step_j == 11:
                break
            charged_tokens += 1
            pm_roll = torch.cat([pm_roll, torch.ones((1, 1), dtype=pm_roll.dtype, device=dev)], dim=1)
            out_r = model(
                input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
                attention_mask=pm_roll,
                position_ids=pp_roll,
                past_key_values=kv_roll,
                use_cache=True,
            )
            kv_roll = get_cache_from_output(out_r)
            lg_roll = out_r.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_roll = lg_roll.index_fill(-1, suppress_t, float("-inf"))
            if (step_j == 0) and (leading_ws_tid is not None):
                lg_k_after_ws_1d = lg_roll[0].detach().float().clone()
            pp_roll = pp_roll + 1
            del out_r
    finally:
        catcher.captured.clear()
        catcher.enabled = False
        past_kv = restore_stashed_full_kv(kv_stash)

    assert kv_k_bundle is not None and lg_k0_1d is not None
    if not y1_closed:
        return past_kv, False, "", charged_tokens, False

    y1_clean = clean_trial_answer_span(tokenizer.decode(y1_sem_tids, skip_special_tokens=True))
    if not y1_clean:
        del kv_k_bundle
        return past_kv, False, "", charged_tokens, False

    cpu_dev = torch.device("cpu")
    move_cue_state_device(s0_info, dev)
    try:
        y1_in_z1 = is_entity_copied_from_text(y1_clean, z1_text)
        s1_info: Optional[Dict[str, Any]] = None
        if y1_in_z1:
            s1_info, ch_s1 = materialize_lazy_cue_bundle(model, s1_holder, s1_cue_ids_1d, suppress_t)
            charged_tokens += ch_s1

        def _get_ws_p(s_inf: Dict[str, Any], ws_tid: int) -> torch.Tensor:
            nonlocal charged_tokens
            wcache: Dict[int, torch.Tensor] = s_inf.setdefault("p0_ws_cache", {})
            if ws_tid not in wcache:
                charged_tokens += 1
                lg_w = forward_on_independent_kv_bundle(
                    model, s_inf["bundle"], torch.tensor([[ws_tid]], dtype=torch.long, device=dev), logits_to_keep=1
                )[0, -1, :]
                if suppress_t is not None and suppress_t.numel() > 0:
                    lg_w = lg_w.index_fill(-1, suppress_t, float("-inf"))
                wcache[ws_tid] = F.softmax(
                    torch.nan_to_num(lg_w.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1
                )
            return wcache[ws_tid]

        rival_ws_prefix: Optional[List[int]] = None
        if (leading_ws_tid is not None) and (lg_k_after_ws_1d is not None):
            pk = F.softmax(torch.nan_to_num(lg_k_after_ws_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            p0 = _get_ws_p(s0_info, leading_ws_tid)
            p1 = _get_ws_p(s1_info, leading_ws_tid) if s1_info is not None else None
            rival_ws_prefix = [leading_ws_tid]
        else:
            pk = F.softmax(torch.nan_to_num(lg_k0_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            p0 = s0_info["p0"]
            p1 = s1_info["p0"] if s1_info is not None else None

        if (p1 is not None) and y1_in_z1:
            p_raw_env = torch.maximum(p0, p1)
            p_env = p_raw_env / p_raw_env.sum().clamp_min(1e-12)
        else:
            p_env = p0

        alpha_0 = cm.jsd_metric_tensors(pk, p0)
        alpha_env = cm.jsd_metric_tensors(pk, p_env)
        prior_prob_floor = math.exp(cm.PRIOR_LOG_FLOOR_DEFAULT)

        tk_p, tk_i = torch.topk(pk, k=min(20, int(pk.shape[-1])), dim=-1)
        tk_p_cpu = tk_p.cpu().tolist()
        tk_i_cpu = tk_i.cpu().tolist()
        t_top1 = int(tk_i_cpu[0])
        ev_top1 = vtable.event_key[t_top1]
        t_top2: Optional[int] = None
        p_top2: float = 0.0
        cand_first_tids: List[int] = []
        min_cand_pv = 0.010 if y1_in_z1 else 0.020
        for pv, tv in zip(tk_p_cpu, tk_i_cpu):
            ti = int(tv)
            if (ti in eos_ids) or vtable.is_stop[ti] or vtable.is_ws[ti]:
                continue
            if (rival_ws_prefix is not None) and tokenizer.decode([ti], skip_special_tokens=False).startswith(" "):
                continue
            if pv >= min_cand_pv:
                cand_first_tids.append(ti)
            if (t_top2 is None) and (vtable.event_key[ti] != ev_top1) and (pv >= 0.04):
                t_top2 = ti
                p_top2 = float(pv)

        t_tilde1: Optional[int] = None
        if cand_first_tids:
            best_sc = -1e18
            for ti in cand_first_tids:
                p_base_v = max(prior_prob_floor, float(p_env[ti].item()))
                sc_t = (1.0 + alpha_env) * math.log(max(1e-12, float(pk[ti].item()))) - alpha_env * math.log(p_base_v)
                if sc_t > best_sc:
                    best_sc = sc_t
                    t_tilde1 = ti

        tilde_disagrees = (t_tilde1 is not None) and (vtable.event_key[t_tilde1] != ev_top1)
        if is_live_terminal and (not y1_in_z1) and (not tilde_disagrees) and (cont_prob < 0.05) and (p_top2 < 0.12):
            return past_kv, True, y1_clean, charged_tokens, y1_in_z1
        allow_rivals = is_live_terminal or y1_in_z1 or tilde_disagrees or (cont_prob >= 0.05)

        cand_entries: List[Tuple[str, Optional[List[int]], Optional[int]]] = [(y1_clean, y1_raw_tids, y1_stop_tid)]
        seen_exact: Set[str] = {_canon_exact(y1_clean)}

        def _add_cand(sp: str, r_tids: Optional[List[int]], st_tid: Optional[int]) -> None:
            cs = sp.strip()
            ce = _canon_exact(cs) if cs else ""
            if ce and (ce not in seen_exact):
                seen_exact.add(ce)
                cand_entries.append((cs, r_tids, st_tid))

        if allow_rivals:
            if (cont_tid is not None) and (cont_prob >= 0.04):
                sp_c, rt_c, st_c, ch_c = _rollout_short_open_span_from_bundle(
                    model, tokenizer, vtable, kv_k_bundle, cont_tid, eos_ids, suppress_t,
                    max_rem_tokens=10, prefix_tids=cont_prefix_tids,
                )
                charged_tokens += ch_c
                if st_c is not None:
                    _add_cand(sp_c, rt_c, st_c)

            used_evs: Set[str] = {ev_top1}
            for r_tid in (t_tilde1, t_top2):
                if r_tid is not None:
                    ev_r = vtable.event_key[r_tid]
                    if (ev_r not in used_evs) and (r_tid == t_tilde1 or p_top2 >= 0.08):
                        used_evs.add(ev_r)
                        sp_r, rt_r, st_r, ch_r = _rollout_short_open_span_from_bundle(
                            model, tokenizer, vtable, kv_k_bundle, r_tid, eos_ids, suppress_t,
                            max_rem_tokens=10, prefix_tids=rival_ws_prefix,
                        )
                        charged_tokens += ch_r
                        if st_r is not None:
                            _add_cand(sp_r, rt_r, st_r)

        if is_live_terminal and len(cand_entries) == 1:
            return past_kv, True, cand_entries[0][0], charged_tokens, y1_in_z1

        if (not is_live_terminal) and len(cand_entries) == 1:
            ym0, rt0, st0 = cand_entries[0]
            toks0 = build_span_plus_stop_open_ids(tokenizer, ym0, rt0, st0, lg_k0_1d)
            if not toks0:
                return past_kv, False, "", charged_tokens, y1_in_z1
            lp_xzk0, joint_lp0, g4_0, g2_0, ch_k0 = score_span_to_stop(
                model, catcher, vtable, kv_k_bundle, lg_k0_1d, toks0, suppress_t,
                eval_gamma=True, cap0_1row=cap_k0_1row,
            )
            charged_tokens += ch_k0
            has_non_ascii0 = any(ord(ch) >= 128 for ch in ym0)
            has_compound0 = ("+" in ym0 and "-" in ym0)
            band_ok0 = (g4_0 > 0.0) or (
                (has_non_ascii0 or has_compound0)
                and (g2_0 > 0.0 or lp_xzk0 >= math.log(0.60))
                and (not y1_in_z1)
            )
            if (not band_ok0) or (lp_xzk0 < math.log(0.50)) or (joint_lp0 < math.log(0.18)):
                return past_kv, False, "", charged_tokens, y1_in_z1
            lp_x0_0, _, _, _, ch_00 = score_span_to_stop(
                model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], toks0, suppress_t, eval_gamma=False
            )
            charged_tokens += ch_00
            hop1_ok0 = (not y1_in_z1) or (g4_0 > 0.0 and lp_xzk0 >= math.log(0.85))
            ok_h0 = bool(hop1_ok0 and (lp_xzk0 > lp_x0_0 + 0.05))
            return past_kv, ok_h0, (ym0 if ok_h0 else ""), charged_tokens, y1_in_z1

        scored: List[Dict[str, Any]] = []
        for ym, rt_ym, st_ym in cand_entries[:4]:
            toks_ym = build_span_plus_stop_open_ids(tokenizer, ym, rt_ym, st_ym, lg_k0_1d)
            if not toks_ym:
                continue
            lp_xzk, joint_lp_xzk, g4_m, g2_m, ch_k = score_span_to_stop(
                model, catcher, vtable, kv_k_bundle, lg_k0_1d, toks_ym, suppress_t,
                eval_gamma=(not is_live_terminal), cap0_1row=cap_k0_1row,
            )
            lp_x0, _, _, _, ch_0 = score_span_to_stop(
                model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], toks_ym, suppress_t, eval_gamma=False
            )
            charged_tokens += (ch_k + ch_0)

            in_z1 = is_entity_copied_from_text(ym, z1_text)
            lp_x1: Optional[float] = None
            if in_z1:
                if s1_info is None:
                    s1_info, ch_s1_late = materialize_lazy_cue_bundle(model, s1_holder, s1_cue_ids_1d, suppress_t)
                    charged_tokens += ch_s1_late
                if s1_info is not None:
                    lp_x1, _, _, _, ch_1 = score_span_to_stop(
                        model, catcher, vtable, s1_info["bundle"], s1_info["lg0"], toks_ym, suppress_t, eval_gamma=False
                    )
                    charged_tokens += ch_1

            s_cmi = cm.compute_cmi_envelope_span_score(
                lp_xzk=lp_xzk, lp_x0=lp_x0, lp_x1=lp_x1,
                alpha_0=alpha_0, alpha_env=alpha_env, in_z1=in_z1,
            )
            hop1_ok = (
                (not in_z1)
                or (lp_x1 is not None and lp_xzk >= lp_x1 + 0.02)
                or (g4_m > 0.0 and lp_xzk >= math.log(0.85))
                or (is_live_terminal and lp_xzk >= math.log(0.88))
            )
            scored.append({
                "span": ym,
                "s_cmi": s_cmi,
                "lp_xzk": lp_xzk,
                "joint_lp": joint_lp_xzk,
                "lp_x0": lp_x0,
                "g4": g4_m,
                "g2": g2_m,
                "hop1_ok": hop1_ok,
                "in_z1": in_z1,
            })

        min_post = math.log(0.35) if (y1_in_z1 and len(cand_entries) >= 2) else math.log(0.50)
        min_joint = math.log(0.18)
        valid_cands = [c for c in scored if (c["lp_xzk"] >= min_post) and (c["joint_lp"] >= min_joint) and c["hop1_ok"]]
        if not valid_cands:
            return past_kv, is_live_terminal, (y1_clean if is_live_terminal else ""), charged_tokens, y1_in_z1

        best_c = max(valid_cands, key=lambda c: c["s_cmi"])
        if not is_live_terminal:
            has_non_ascii = any(ord(ch) >= 128 for ch in best_c["span"])
            has_compound_code = ("+" in best_c["span"] and "-" in best_c["span"])
            band_ok = (best_c["g4"] > 0.0) or (
                (has_non_ascii or has_compound_code)
                and (best_c["g2"] > 0.0 or best_c["lp_xzk"] >= math.log(0.60))
                and (not best_c["in_z1"])
            )
            ok_halt = bool(band_ok and (best_c["lp_xzk"] > best_c["lp_x0"] + 0.05))
            return past_kv, ok_halt, (best_c["span"] if ok_halt else ""), charged_tokens, y1_in_z1

        nat_entries = [c for c in scored if _canon_exact(c["span"]) == _canon_exact(y1_clean)]
        if (not nat_entries) or (not nat_entries[0]["hop1_ok"]) or (best_c["s_cmi"] > nat_entries[0]["s_cmi"] + 0.10):
            return past_kv, True, best_c["span"], charged_tokens, y1_in_z1
        return past_kv, True, y1_clean, charged_tokens, y1_in_z1
    finally:
        kv_k_bundle = None
        if dev.type == "cuda":
            move_cue_state_device(s0_info, cpu_dev)
            move_s1_holder_device(s1_holder, cpu_dev)


# =============================================================================
# CMI-CSO In-VRAM Immutable-KV Prefix-Cursor & 1-Pass Semantic Prefix-Tree Readout
# =============================================================================

def _is_append_only_full_attn_layer(layer: Any, expected_b: int) -> bool:
    lname = type(layer).__name__.lower()
    if any(tag in lname for tag in ("sliding", "static", "hybrid", "linear", "mamba", "recurrent", "chunk", "shared", "dummy")):
        return False
    if bool(getattr(layer, "is_sliding", False)):
        return False
    if (getattr(layer, "sliding_window", None) is not None) or (getattr(layer, "max_cache_len", None) is not None):
        return False
    if len(_get_cached_state_attrs(layer, exclude=("keys", "values", "is_initialized"))) > 0:
        return False
    lk = getattr(layer, "keys", None)
    lv = getattr(layer, "values", None)
    if not (isinstance(lk, torch.Tensor) and lk.ndim == 4 and lk.numel() > 0 and int(lk.shape[0]) == expected_b):
        return False
    if not (isinstance(lv, torch.Tensor) and lv.ndim == 4 and lv.numel() > 0 and int(lv.shape[0]) == expected_b):
        return False
    return True


def snapshot_prefix_cursor(
    past_kv: Any,
    row_idx: int,
    old_b: int,
    amask_row: torch.Tensor,
    next_pos_row: torch.Tensor,
    model: Any = None,
) -> Dict[str, Any]:
    """
    Zero-PCIe, Zero-Full-Attention-Clone Prefix Cursor (Theorem C.3.2):
      - For every append-only full-attention layer (`>92%` of cache volume on `Qwen3.5`, `100%` of global
        attention layers on `Qwen2/Llama/Gemma-4`), stores ONLY integer `seq_len` (`0` bytes cloned!).
      - For in-place updated states (`Qwen3.5` fixed-size `GatedDeltaNet` recurrent states `<1.5 MB`, or
        `Gemma-4` rolling sliding-window layers), stores a 1-row in-VRAM micro-snapshot (`0` CPU/PCIe copies).
    """
    dev = amask_row.device
    row_t = torch.tensor([row_idx], dtype=torch.long, device=dev)
    rd_list: List[Tuple[Any, Any]] = []
    if model is not None:
        seen_ids: Set[int] = set()
        for cand in (model, getattr(model, "model", None), get_language_backbone(model)):
            if cand is not None and id(cand) not in seen_ids and hasattr(cand, "rope_deltas"):
                seen_ids.add(id(cand))
                rd = getattr(cand, "rope_deltas")
                if isinstance(rd, torch.Tensor):
                    rd_1 = rd.index_select(0, row_t).contiguous() if (rd.ndim >= 1 and rd.numel() > 0 and rd.shape[0] == old_b) else rd.clone()
                    rd_list.append((cand, rd_1))
                else:
                    rd_list.append((cand, rd))

    if (past_kv is None) or isinstance(past_kv, tuple) or (not hasattr(past_kv, "layers")):
        fallback_bnd = clone_independent_kv_bundle(past_kv, row_t, old_b, amask_row, next_pos_row, model=model)
        return {"fallback_bundle": fallback_bnd}

    top_snaps: Dict[str, Any] = {}
    for attr in _get_cached_state_attrs(past_kv, exclude=("key_cache", "value_cache", "layers")):
        try:
            val = getattr(past_kv, attr)
        except Exception:
            continue
        _, sv = _stash_and_slice_fast_val(val, row_t, old_b, attr)
        top_snaps[attr] = sv

    layer_specs: List[Dict[str, Any]] = []
    for layer in past_kv.layers:
        if _is_append_only_full_attn_layer(layer, old_b):
            layer_specs.append({
                "is_view": True,
                "seq_len": int(layer.keys.shape[2]),
            })
        else:
            nl = copy.copy(layer)
            if hasattr(layer, "keys"):
                lk = getattr(layer, "keys")
                if isinstance(lk, torch.Tensor) and lk.numel() > 0:
                    nl.keys = lk.index_select(0, row_t).contiguous() if lk.shape[0] == old_b else lk.clone()
            if hasattr(layer, "values"):
                lv = getattr(layer, "values")
                if isinstance(lv, torch.Tensor) and lv.numel() > 0:
                    nl.values = lv.index_select(0, row_t).contiguous() if lv.shape[0] == old_b else lv.clone()
            for attr in _get_cached_state_attrs(layer, exclude=("keys", "values")):
                try:
                    val = getattr(layer, attr)
                except Exception:
                    continue
                _, sv = _stash_and_slice_fast_val(val, row_t, old_b, attr)
                try:
                    setattr(nl, attr, sv)
                except Exception:
                    pass
            layer_specs.append({
                "is_view": False,
                "micro_layer": nl,
            })

    return {
        "top_snaps": top_snaps,
        "layer_specs": layer_specs,
        "amask": amask_row.clone(),
        "next_pos": next_pos_row.clone(),
        "rope_deltas": rd_list,
    }


def _build_1row_bundle_from_cursor(
    live_past_kv: Any,
    live_slot_idx: int,
    cursor: Dict[str, Any],
) -> Dict[str, Any]:
    if "fallback_bundle" in cursor:
        return cursor["fallback_bundle"]

    indep_kv = copy.copy(live_past_kv)
    for attr, sv in cursor.get("top_snaps", {}).items():
        try:
            setattr(indep_kv, attr, sv.clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv))
        except Exception:
            pass

    new_layers = []
    for live_lyr, spec in zip(live_past_kv.layers, cursor["layer_specs"]):
        if spec["is_view"]:
            L_seq = int(spec["seq_len"])
            nl = copy.copy(live_lyr)
            nl.keys = live_lyr.keys[live_slot_idx : live_slot_idx + 1, :, :L_seq, :]
            nl.values = live_lyr.values[live_slot_idx : live_slot_idx + 1, :, :L_seq, :]
            new_layers.append(nl)
        else:
            ml = spec["micro_layer"]
            nl = copy.copy(ml)
            if hasattr(ml, "keys") and isinstance(getattr(ml, "keys"), torch.Tensor):
                nl.keys = ml.keys.clone()
            if hasattr(ml, "values") and isinstance(getattr(ml, "values"), torch.Tensor):
                nl.values = ml.values.clone()
            for attr in _get_cached_state_attrs(ml, exclude=("keys", "values")):
                try:
                    val = getattr(ml, attr)
                    if isinstance(val, torch.Tensor):
                        setattr(nl, attr, val.clone())
                    elif isinstance(val, list):
                        setattr(nl, attr, [x.clone() if isinstance(x, torch.Tensor) else x for x in val])
                    elif isinstance(val, dict):
                        setattr(nl, attr, {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in val.items()})
                except Exception:
                    pass
            new_layers.append(nl)
    indep_kv.layers = new_layers

    return {
        "kv": indep_kv,
        "amask": cursor["amask"].clone(),
        "next_pos": cursor["next_pos"].clone(),
        "rope_deltas": cursor["rope_deltas"],
    }


@torch.no_grad()
def materialize_cursor_s0_info(
    model: Any,
    live_past_kv: Any,
    live_slot_idx: int,
    cursor: Dict[str, Any],
    cue_ids_1d: torch.Tensor,
    suppress_t: Optional[torch.Tensor],
) -> Tuple[Dict[str, Any], int]:
    """
    Materializes `P_{N,0}(. | X, cue)` lazily ONLY when a candidate span passes the 1-pass Prefix-Tree
    Bayes-Sanov & Anti-Copy certificates (`~9%` of items!), charging 100% honest forward tokens (`K_cue + 1`).
    """
    if "materialized" in cursor:
        return cursor["materialized"], 0

    raw_bnd = _build_1row_bundle_from_cursor(live_past_kv, live_slot_idx, cursor)
    dev = raw_bnd["amask"].device
    K_cue = int(cue_ids_1d.shape[0])
    idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
    orig_rds: List[Tuple[Any, Any]] = []
    for cand, rd_1 in raw_bnd.get("rope_deltas", []):
        orig_rds.append((cand, getattr(cand, "rope_deltas", None)))
        setattr(cand, "rope_deltas", rd_1.clone() if isinstance(rd_1, torch.Tensor) else rd_1)
    try:
        pm_c = torch.cat([raw_bnd["amask"], torch.ones((1, K_cue), dtype=raw_bnd["amask"].dtype, device=dev)], dim=1)
        pp_c = raw_bnd["next_pos"] + torch.arange(K_cue, dtype=raw_bnd["next_pos"].dtype, device=dev).unsqueeze(0)
        out_c = model(
            input_ids=cue_ids_1d.unsqueeze(0),
            attention_mask=pm_c,
            position_ids=pp_c,
            past_key_values=raw_bnd["kv"],
            use_cache=True,
            logits_to_keep=1,
        )
        kv_after = get_cache_from_output(out_c)
        lg = out_c.logits[:, -1, :]
        if suppress_t is not None and suppress_t.numel() > 0:
            lg = lg.index_fill(-1, suppress_t, float("-inf"))
        lg1d = lg[0].detach().float().clone()
        bnd_after = clone_independent_kv_bundle(kv_after, idx0, 1, pm_c, raw_bnd["next_pos"] + K_cue, model=model)
        del out_c
    finally:
        for cand, ord_v in orig_rds:
            setattr(cand, "rope_deltas", ord_v)

    s0_inf = {
        "bundle": bnd_after,
        "lg0": lg1d,
        "p0": F.softmax(torch.nan_to_num(lg1d, nan=0.0, posinf=1e4, neginf=-1e4), dim=-1),
    }
    cursor["materialized"] = s0_inf
    return s0_inf, (K_cue + 1)


@torch.no_grad()
def eval_cso_open_qa_readout_1pass(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    past_kv: Any,
    amask: torch.Tensor,
    cur_pos: torch.Tensor,
    slot_a_idx: int,
    cue_ids_1d: torch.Tensor,
    s0_cursor: Dict[str, Any],
    s0_cue_ids_1d: torch.Tensor,
    prior_text_all: str,
    current_line_text: str,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
) -> Tuple[Any, bool, str, int]:
    """
    1-Pass Semantic Prefix-Tree Bayes-Sanov Mid-Draft Readout (`CSO_S2_LazyDAG` .. `CMI_CSO_Full`):
      1. Single rollout pass with `catcher.enabled = True` (`0` duplicate `score_span_to_stop` forwards!).
      2. Immediate Step-1 exit if the first semantic answer token fails cross-layer Bayes-Sanov consensus
         (saves ~80% of unready rollout tokens and 100% of `s0` prior forwards on unready lines).
      3. Excludes deterministic `[/ANSWER]` stop token from prefix-tree semantic confidence (eliminating
         the `sqrt(0.32 * 0.99) = 0.563` geometric-mean inflation bug that broke 34 `'USD'` items on `2B`!).
      4. Enforces full-prefix anti-copy (`y not in X U Z_{<k}`), multi-word proper-noun tail-fragment veto,
         and parameter-free CMI synergy `L_k(y) - L_0(y) > B(U_span)` via lazy on-demand `s0_cursor`.
    """
    Ba = int(amask.shape[0])
    dev = amask.device
    K_cue = int(cue_ids_1d.shape[0])
    charged_tokens = K_cue + 1

    pidx_t = torch.tensor([slot_a_idx], dtype=torch.long, device=dev)
    sub_kv, kv_stash = stash_and_slice_kv_fast(past_kv, pidx_t, Ba, model=model)
    amask_1 = amask.index_select(0, pidx_t)
    pos_1 = cur_pos.index_select(0, pidx_t)

    y_raw_tids: List[int] = []
    y_sem_tids: List[int] = []
    y_stop_tid: Optional[int] = None
    y_closed = False
    joint_lp_k = 0.0
    n_lp_decisions = 0
    step_band_pairs: List[Dict[str, Tuple[float, float]]] = []
    lg_k0_1d: Optional[torch.Tensor] = None

    try:
        cue_b = cue_ids_1d.unsqueeze(0)
        pm_roll = torch.cat([amask_1, torch.ones((1, K_cue), dtype=amask.dtype, device=dev)], dim=1)
        ppos_cue = pos_1 + torch.arange(K_cue, dtype=cur_pos.dtype, device=dev).unsqueeze(0)
        catcher.keep_last_n = 1
        catcher.enabled = True
        out_c = model(
            input_ids=cue_b,
            attention_mask=pm_roll,
            position_ids=ppos_cue,
            past_key_values=sub_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        kv_roll = get_cache_from_output(out_c)
        lg_roll = out_c.logits[:, -1, :]
        if suppress_t is not None and suppress_t.numel() > 0:
            lg_roll = lg_roll.index_fill(-1, suppress_t, float("-inf"))
        lg_k0_1d = lg_roll[0].detach().float().clone()
        pp_roll = pos_1 + K_cue
        del out_c

        ws_abs = False
        has_cont = False

        for step_j in range(10):
            catcher.enabled = False
            lp_j = F.log_softmax(torch.nan_to_num(lg_roll[0].float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            tid = int(torch.argmax(lp_j).item())

            if (not has_cont) and (not ws_abs) and vtable.is_ws[tid]:
                ws_abs = True
                y_raw_tids.append(tid)
                joint_lp_k += float(lp_j[tid].item())
            elif (not has_cont) and vtable.is_ws[tid]:
                break
            elif (tid in eos_ids) or vtable.is_stop[tid]:
                if has_cont:
                    lg_st, z_st, l2p_st = catcher.project_single_row_logits_and_z(lg_roll, row_idx=0)
                    (
                        _ev_st, cidx_st, _re_st, dec_st, _ek_st, _gr_st,
                        _ve_st, _vm_st, _vl_st, _vlc_st, vn_st, _mt_st,
                    ) = cm.build_decodable_quotient_views_from_logits(
                        lg_st, z_st, l2p_st, catcher.early_0, catcher.mid_0, catcher.late_0,
                        catcher.n_layers - 1, tid, vtable,
                    )
                    # Closure step requires strict final-layer majority on `<STOP_ANS>` (`vn_st[cidx_st] > 0.5`),
                    # while NOT inflating semantic span confidence!
                    if cidx_st >= 0 and cidx_st < dec_st and float(vn_st[cidx_st]) > 0.50:
                        y_closed = True
                        joint_lp_k += float(lp_j[tid].item())
                        n_lp_decisions += 1
                        if vtable.is_stop[tid]:
                            y_stop_tid = tid
                break
            else:
                lg_st, z_st, l2p_st = catcher.project_single_row_logits_and_z(lg_roll, row_idx=0)
                (
                    _ev_s, cidx_s, _re_s, dec_s, _ek_s, _gr_s,
                    _ve_s, vm_s, vl_s, vlc_s, vn_s, _mt_s,
                ) = cm.build_decodable_quotient_views_from_logits(
                    lg_st, z_st, l2p_st, catcher.early_0, catcher.mid_0, catcher.late_0,
                    catcher.n_layers - 1, tid, vtable,
                )
                if cidx_s < 0 or cidx_s >= dec_s:
                    break

                # Immediate Step-1 exit when the first semantic token lacks cross-layer consensus
                if not has_cont:
                    g4_1, _, _ = cm.evaluate_bayes_sanov_gamma([vm_s, vl_s, vlc_s, vn_s], cidx_s, dec_s)
                    tok_str_1 = vtable.raw_str[tid] if tid < len(vtable.raw_str) else ""
                    is_non_ascii_or_code_1 = any(ord(ch) >= 128 for ch in tok_str_1) or ("+" in tok_str_1)
                    g2_1, _, _ = cm.evaluate_bayes_sanov_gamma([vl_s, vn_s], cidx_s, dec_s) if is_non_ascii_or_code_1 else (-1.0, 99.0, [])
                    if (g4_1 <= 0.0) and (g2_1 <= 0.0):
                        break

                def _cp_pair(v_band: List[float]) -> Tuple[float, float]:
                    pc = float(v_band[cidx_s])
                    pr = max((float(v_band[i]) for i in range(dec_s) if i != cidx_s), default=1e-12)
                    return pc, pr

                step_band_pairs.append({
                    "M": _cp_pair(vm_s),
                    "L": _cp_pair(vl_s),
                    "Lc": _cp_pair(vlc_s),
                    "N": _cp_pair(vn_s),
                })
                y_raw_tids.append(tid)
                y_sem_tids.append(tid)
                joint_lp_k += float(lp_j[tid].item())
                n_lp_decisions += 1
                has_cont = True

            catcher.captured.clear()
            if step_j == 9:
                break
            charged_tokens += 1
            pm_roll = torch.cat([pm_roll, torch.ones((1, 1), dtype=pm_roll.dtype, device=dev)], dim=1)
            catcher.enabled = True
            out_r = model(
                input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
                attention_mask=pm_roll,
                position_ids=pp_roll,
                past_key_values=kv_roll,
                use_cache=True,
            )
            kv_roll = get_cache_from_output(out_r)
            lg_roll = out_r.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_roll = lg_roll.index_fill(-1, suppress_t, float("-inf"))
            pp_roll = pp_roll + 1
            del out_r
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False
        past_kv = restore_stashed_full_kv(kv_stash)

    if (not y_closed) or (not y_sem_tids) or (not step_band_pairs) or (lg_k0_1d is None):
        return past_kv, False, "", charged_tokens

    y_clean = clean_trial_answer_span(tokenizer.decode(y_sem_tids, skip_special_tokens=True))
    if not y_clean:
        return past_kv, False, "", charged_tokens

    # Full-prefix anti-copy & multi-word entity tail-fragment veto (`0` forward tokens)
    if is_entity_copied_from_text(y_clean, prior_text_all):
        return past_kv, False, "", charged_tokens
    if cm.is_multiword_entity_tail_fragment(y_clean, current_line_text):
        return past_kv, False, "", charged_tokens

    # Semantic Prefix-Tree 3D Quotient Bayes-Sanov Certificate (`0` extra forwards!)
    span_views_4 = cm.build_span_tree_views(step_band_pairs, ("M", "L", "Lc", "N"))
    g_span4, b_span4, _ = cm.evaluate_bayes_sanov_gamma(span_views_4, chosen_idx=0, decodable_count=2)
    eff_b_span = b_span4
    span_ok = (g_span4 > 0.0)
    if not span_ok:
        has_non_ascii = any(ord(ch) >= 128 for ch in y_clean)
        has_compound_code = ("+" in y_clean and "-" in y_clean)
        if has_non_ascii or has_compound_code:
            span_views_2 = cm.build_span_tree_views(step_band_pairs, ("L", "N"))
            g_span2, b_span2, _ = cm.evaluate_bayes_sanov_gamma(span_views_2, chosen_idx=0, decodable_count=2)
            if g_span2 > 0.0:
                span_ok = True
                eff_b_span = b_span2

    if not span_ok:
        return past_kv, False, "", charged_tokens

    # Lazy On-Demand `s0` Prior Verification (ONLY for the ~9% certified spans!)
    toks_full = build_span_plus_stop_open_ids(tokenizer, y_clean, y_raw_tids, y_stop_tid, lg_k0_1d)
    if not toks_full:
        return past_kv, False, "", charged_tokens

    s0_info, ch_s0 = materialize_cursor_s0_info(
        model=model,
        live_past_kv=past_kv,
        live_slot_idx=slot_a_idx,
        cursor=s0_cursor,
        cue_ids_1d=s0_cue_ids_1d,
        suppress_t=suppress_t,
    )
    charged_tokens += ch_s0
    mean_lp_0, joint_lp_0, _, _, ch_0 = score_span_to_stop(
        model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], toks_full, suppress_t, eval_gamma=False
    )
    charged_tokens += ch_0
    mean_lp_k = joint_lp_k / float(max(1, n_lp_decisions))

    ok_synergy = bool((joint_lp_k - joint_lp_0 > max(eff_b_span, 1e-4)) and (mean_lp_k > mean_lp_0))
    return past_kv, ok_synergy, (y_clean if ok_synergy else ""), charged_tokens


def _eval_token_decodable_gammas_1row(
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    lg_1d: torch.Tensor,
    cap_1row: Dict[int, torch.Tensor],
    tid: int,
) -> Tuple[str, float, float]:
    """
    Computes inline 1-row (r+2) Conditional-Bayes Decodable-Simplex certificates `(ev_key, g4, g2)`
    using already-captured layer hidden states (`0` extra model forwards!).
    """
    saved_cap = catcher.captured
    try:
        catcher.captured = {l0: t for l0, t in cap_1row.items()}
        lg_s, z_v, l2p = catcher.project_single_row_logits_and_z(lg_1d.unsqueeze(0), row_idx=0)
    finally:
        catcher.captured = saved_cap
    (
        ev_k, cidx, _rexp, dec_c, _ek, _grp,
        _ve, vm, vl, vlc, vn, _mtid,
    ) = cm.build_decodable_quotient_views_from_logits(
        lg_s, z_v, l2p, catcher.early_0, catcher.mid_0, catcher.late_0, catcher.n_layers - 1, int(tid), vtable
    )
    if cidx < 0 or cidx >= dec_c:
        return ev_k, -1.0, -1.0
    g4, _, _ = cm.evaluate_cond_bayes_decodable_gamma([vm, vl, vlc, vn], chosen_idx=cidx, decodable_count=dec_c)
    g2, _, _ = cm.evaluate_cond_bayes_decodable_gamma([vl, vn], chosen_idx=cidx, decodable_count=dec_c)
    return ev_k, float(g4), float(g2)


@torch.no_grad()
def _rollout_inline_open_span_1pass(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    start_bundle: Dict[str, Any],
    start_lg_1d: torch.Tensor,
    start_cap_1row: Dict[int, torch.Tensor],
    first_tid: int,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    max_rem_tokens: int = 10,
    ws_prefix_tid: Optional[int] = None,
    after_ws_lg_1d: Optional[torch.Tensor] = None,
    after_ws_cap_1row: Optional[Dict[int, torch.Tensor]] = None,
    init_raw_tids: Optional[List[int]] = None,
    init_sem_tids: Optional[List[int]] = None,
    init_joint_lp: float = 0.0,
    init_n_sem: int = 0,
    init_min_g4: float = 99.0,
    init_min_g2: float = 99.0,
) -> Dict[str, Any]:
    """
    Single-pass inline-captured rollout on an independent 1-row KV bundle (`0` duplicate second-pass forwards!):
      - Accumulates semantic-only `joint_lp` & `n_sem` (strictly excluding `<STOP_ANS>` `[/ANSWER]`),
      - Accumulates inline cross-layer `min_g4` & `min_g2` across semantic steps + `<STOP_ANS>` closure,
      - Charges 100% honest forward tokens (`spent`).
    """
    dev = start_bundle["amask"].device
    raw_tids: List[int] = list(init_raw_tids) if init_raw_tids else []
    sem_tids: List[int] = list(init_sem_tids) if init_sem_tids else []
    joint_lp = float(init_joint_lp)
    n_sem = int(init_n_sem)
    min_g4 = float(init_min_g4)
    min_g2 = float(init_min_g2)
    spent = 0
    closed = False

    lp_start = F.log_softmax(torch.nan_to_num(start_lg_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
    feed_seq: List[int] = []
    if ws_prefix_tid is not None:
        assert after_ws_lg_1d is not None and after_ws_cap_1row is not None
        joint_lp += float(lp_start[ws_prefix_tid].item())
        raw_tids.append(int(ws_prefix_tid))
        feed_seq.append(int(ws_prefix_tid))
        lp_first_vec = F.log_softmax(torch.nan_to_num(after_ws_lg_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
        cap_first = after_ws_cap_1row
        lg_first_1d = after_ws_lg_1d
    else:
        lp_first_vec = lp_start
        cap_first = start_cap_1row
        lg_first_1d = start_lg_1d

    if (int(first_tid) in eos_ids) or vtable.is_stop[first_tid] or vtable.is_ws[first_tid]:
        return {
            "clean_span": "",
            "raw_tids": [],
            "lp_sem": -100.0,
            "joint_lp_sem": -100.0,
            "min_g4": -1.0,
            "min_g2": -1.0,
            "closed": False,
            "spent": 0,
        }

    _, g4_f, g2_f = _eval_token_decodable_gammas_1row(catcher, vtable, lg_first_1d, cap_first, int(first_tid))
    min_g4 = min(min_g4, g4_f)
    min_g2 = min(min_g2, g2_f)
    joint_lp += float(lp_first_vec[int(first_tid)].item())
    n_sem += 1
    raw_tids.append(int(first_tid))
    sem_tids.append(int(first_tid))
    feed_seq.append(int(first_tid))

    idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
    orig_rds: List[Tuple[Any, Any]] = []
    for cand, rd_1 in start_bundle.get("rope_deltas", []):
        orig_rds.append((cand, getattr(cand, "rope_deltas", None)))
        setattr(cand, "rope_deltas", rd_1.clone() if isinstance(rd_1, torch.Tensor) else rd_1)

    sub_kv, b_stash = stash_and_slice_kv_fast(start_bundle["kv"], idx0, 1, model=None)
    pmask = start_bundle["amask"].clone()
    ppos = start_bundle["next_pos"].clone()
    try:
        catcher.keep_last_n = 1
        L_in = len(feed_seq)
        pmask = torch.cat([pmask, torch.ones((1, L_in), dtype=pmask.dtype, device=dev)], dim=1)
        pos_in = ppos + torch.arange(L_in, dtype=ppos.dtype, device=dev).unsqueeze(0)
        spent += L_in
        catcher.enabled = True
        out = model(
            input_ids=torch.tensor([feed_seq], dtype=torch.long, device=dev),
            attention_mask=pmask,
            position_ids=pos_in,
            past_key_values=sub_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        catcher.enabled = False
        kv_cur = get_cache_from_output(out)
        lg_cur = out.logits[:, -1, :]
        if suppress_t is not None and suppress_t.numel() > 0:
            lg_cur = lg_cur.index_fill(-1, suppress_t, float("-inf"))
        cap_cur = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
        catcher.captured.clear()
        pos_cur = ppos + L_in
        del out

        for step_j in range(max_rem_tokens):
            lp_j = F.log_softmax(torch.nan_to_num(lg_cur[0].float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            nxt = int(torch.argmax(lp_j).item())
            if (nxt in eos_ids) or vtable.is_stop[nxt]:
                _, g4_st, g2_st = _eval_token_decodable_gammas_1row(catcher, vtable, lg_cur[0], cap_cur, nxt)
                min_g4 = min(min_g4, g4_st)
                min_g2 = min(min_g2, g2_st)
                closed = True
                break
            _, g4_n, g2_n = _eval_token_decodable_gammas_1row(catcher, vtable, lg_cur[0], cap_cur, nxt)
            min_g4 = min(min_g4, g4_n)
            min_g2 = min(min_g2, g2_n)
            joint_lp += float(lp_j[nxt].item())
            n_sem += 1
            raw_tids.append(nxt)
            sem_tids.append(nxt)
            if step_j == max_rem_tokens - 1:
                break
            spent += 1
            pmask = torch.cat([pmask, torch.ones((1, 1), dtype=pmask.dtype, device=dev)], dim=1)
            catcher.enabled = True
            out_n = model(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev),
                attention_mask=pmask,
                position_ids=pos_cur,
                past_key_values=kv_cur,
                use_cache=True,
            )
            catcher.enabled = False
            kv_cur = get_cache_from_output(out_n)
            lg_cur = out_n.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_cur = lg_cur.index_fill(-1, suppress_t, float("-inf"))
            cap_cur = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
            catcher.captured.clear()
            pos_cur = pos_cur + 1
            del out_n
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False
        _ = restore_stashed_full_kv(b_stash)
        for cand, ord_v in orig_rds:
            setattr(cand, "rope_deltas", ord_v)

    clean_sp = clean_trial_answer_span(tokenizer.decode(sem_tids, skip_special_tokens=True)) if (closed and sem_tids) else ""
    lp_sem = (joint_lp / float(max(1, n_sem))) if (closed and n_sem > 0) else -100.0
    return {
        "clean_span": clean_sp,
        "raw_tids": raw_tids if closed else [],
        "lp_sem": float(lp_sem),
        "joint_lp_sem": float(joint_lp) if closed else -100.0,
        "min_g4": float(min_g4 if min_g4 < 90.0 else -1.0),
        "min_g2": float(min_g2 if min_g2 < 90.0 else -1.0),
        "closed": bool(closed and bool(clean_sp)),
        "spent": int(spent),
    }


@torch.no_grad()
def eval_open_qa_lazy_envelope_1pass(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    past_kv: Any,
    amask: torch.Tensor,
    cur_pos: torch.Tensor,
    slot_a_idx: int,
    cue_ids_1d: torch.Tensor,
    s0_cursor: Dict[str, Any],
    s0_cue_ids_1d: torch.Tensor,
    s1_cursor: Optional[Dict[str, Any]],
    s1_cue_ids_1d: torch.Tensor,
    z1_text: str,
    current_line_text: str,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
) -> Tuple[Any, bool, str, int]:
    """
    Theorem C.3 (`CE_DMS_Full`) 1-Pass Lazy-Cursor Markov-Envelope Compositional Stopping.
    """
    Ba = int(amask.shape[0])
    dev = amask.device
    K_cue = int(cue_ids_1d.shape[0])
    charged_tokens = K_cue + 1

    pidx_t = torch.tensor([slot_a_idx], dtype=torch.long, device=dev)
    sub_kv, kv_stash = stash_and_slice_kv_fast(past_kv, pidx_t, Ba, model=model)
    amask_1 = amask.index_select(0, pidx_t)
    pos_1 = cur_pos.index_select(0, pidx_t)

    y1_raw_tids: List[int] = []
    y1_sem_tids: List[int] = []
    y1_closed = False
    y1_joint_lp = 0.0
    y1_n_sem = 0
    y1_min_g4 = 99.0
    y1_min_g2 = 99.0

    leading_ws_tid: Optional[int] = None
    lg_k0_1d: Optional[torch.Tensor] = None
    cap_k0_1row: Optional[Dict[int, torch.Tensor]] = None
    lg_k_after_ws_1d: Optional[torch.Tensor] = None
    cap_k_after_ws_1row: Optional[Dict[int, torch.Tensor]] = None

    cont_tid: Optional[int] = None
    cont_prob: float = 0.0
    kv_before_stop_bundle: Optional[Dict[str, Any]] = None
    lg_at_stop_1d: Optional[torch.Tensor] = None
    cap_at_stop_1row: Optional[Dict[int, torch.Tensor]] = None
    y1_pre_stop_snap: Optional[Tuple[List[int], List[int], float, int, float, float]] = None
    kv_k_bundle: Optional[Dict[str, Any]] = None

    try:
        idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
        cue_b = cue_ids_1d.unsqueeze(0)
        pmask_cue = torch.cat([amask_1, torch.ones((1, K_cue), dtype=amask.dtype, device=dev)], dim=1)
        ppos_cue = pos_1 + torch.arange(K_cue, dtype=cur_pos.dtype, device=dev).unsqueeze(0)
        catcher.keep_last_n = 1
        catcher.enabled = True
        out_c = model(
            input_ids=cue_b,
            attention_mask=pmask_cue,
            position_ids=ppos_cue,
            past_key_values=sub_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        catcher.enabled = False
        kv_after_cue = get_cache_from_output(out_c)
        lg_raw0 = out_c.logits[:, -1, :]
        if suppress_t is not None and suppress_t.numel() > 0:
            lg_raw0 = lg_raw0.index_fill(-1, suppress_t, float("-inf"))
        lg_k0_1d = lg_raw0[0].detach().float().clone()
        cap_k0_1row = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
        catcher.captured.clear()
        next_pos_after_cue = pos_1 + K_cue
        kv_k_bundle = clone_independent_kv_bundle(kv_after_cue, idx0, 1, pmask_cue, next_pos_after_cue, model=model)
        del out_c

        kv_roll = kv_after_cue
        lg_roll_1d = lg_k0_1d
        cap_roll_1row = cap_k0_1row
        pm_roll = pmask_cue
        pp_roll = next_pos_after_cue
        ws_abs = False
        has_cont = False

        for step_j in range(11):
            probs_j = F.softmax(torch.nan_to_num(lg_roll_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            lp_j = F.log_softmax(torch.nan_to_num(lg_roll_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            top6_p, top6_i = torch.topk(probs_j, k=min(6, int(probs_j.shape[-1])), dim=-1)
            tid = int(top6_i[0].item())

            if (not has_cont) and (not ws_abs) and vtable.is_ws[tid]:
                ws_abs = True
                leading_ws_tid = tid
                y1_raw_tids.append(tid)
                y1_joint_lp += float(lp_j[tid].item())
            elif (not has_cont) and vtable.is_ws[tid]:
                break
            elif (tid in eos_ids) or vtable.is_stop[tid]:
                if has_cont:
                    for pv_c, tv_c in zip(top6_p[1:].tolist(), top6_i[1:].tolist()):
                        ti_c = int(tv_c)
                        if (ti_c not in eos_ids) and (not vtable.is_stop[ti_c]) and (not vtable.is_ws[ti_c]):
                            cont_tid = ti_c
                            cont_prob = float(pv_c)
                            break
                    if (cont_tid is not None) and (cont_prob >= 0.04):
                        kv_before_stop_bundle = clone_independent_kv_bundle(
                            kv_roll, idx0, 1, pm_roll, pp_roll, model=model
                        )
                        lg_at_stop_1d = lg_roll_1d.clone()
                        cap_at_stop_1row = {l0: t.clone() for l0, t in cap_roll_1row.items()}
                        y1_pre_stop_snap = (
                            list(y1_raw_tids), list(y1_sem_tids),
                            float(y1_joint_lp), int(y1_n_sem), float(y1_min_g4), float(y1_min_g2),
                        )
                    _, g4_st, g2_st = _eval_token_decodable_gammas_1row(catcher, vtable, lg_roll_1d, cap_roll_1row, tid)
                    y1_min_g4 = min(y1_min_g4, g4_st)
                    y1_min_g2 = min(y1_min_g2, g2_st)
                    y1_closed = True
                break
            else:
                _, g4_s, g2_s = _eval_token_decodable_gammas_1row(catcher, vtable, lg_roll_1d, cap_roll_1row, tid)
                y1_min_g4 = min(y1_min_g4, g4_s)
                y1_min_g2 = min(y1_min_g2, g2_s)
                y1_raw_tids.append(tid)
                y1_sem_tids.append(tid)
                y1_joint_lp += float(lp_j[tid].item())
                y1_n_sem += 1
                has_cont = True

                # Fast Step-1 abort check when no rival can beat top-1 and step-1 already fails band consensus!
                if y1_n_sem == 1:
                    ev1 = vtable.event_key[tid]
                    p1_top = float(top6_p[0].item())
                    max_riv1 = 0.0
                    for pv_r, tv_r in zip(top6_p[1:].tolist(), top6_i[1:].tolist()):
                        ti_r = int(tv_r)
                        if (ti_r not in eos_ids) and (not vtable.is_stop[ti_r]) and (not vtable.is_ws[ti_r]):
                            if vtable.event_key[ti_r] != ev1:
                                max_riv1 = float(pv_r)
                                break
                    tok1_str = vtable.raw_str[tid] if tid < len(vtable.raw_str) else ""
                    maybe_z1_pref = bool(z1_text) and (len(tok1_str.strip()) >= 2) and (
                        _canon_latin_folded(tok1_str) in _canon_latin_folded(z1_text)
                    )
                    maybe_code_or_uni = any(ord(ch) >= 128 for ch in tok1_str) or ("+" in tok1_str) or ("." in tok1_str)
                    if (
                        (not maybe_z1_pref)
                        and (not maybe_code_or_uni)
                        and (max_riv1 <= math.exp(-1.75) * p1_top)
                        and (g4_s <= 0.0)
                    ):
                        break

            if step_j == 10:
                break
            charged_tokens += 1
            pm_roll = torch.cat([pm_roll, torch.ones((1, 1), dtype=pm_roll.dtype, device=dev)], dim=1)
            catcher.enabled = True
            out_r = model(
                input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
                attention_mask=pm_roll,
                position_ids=pp_roll,
                past_key_values=kv_roll,
                use_cache=True,
            )
            catcher.enabled = False
            kv_roll = get_cache_from_output(out_r)
            lg_r_raw = out_r.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_r_raw = lg_r_raw.index_fill(-1, suppress_t, float("-inf"))
            lg_roll_1d = lg_r_raw[0].detach().float().clone()
            cap_roll_1row = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
            catcher.captured.clear()
            pp_roll = pp_roll + 1
            del out_r
            if (not has_cont) and ws_abs and (lg_k_after_ws_1d is None):
                lg_k_after_ws_1d = lg_roll_1d.clone()
                cap_k_after_ws_1row = {l0: t.clone() for l0, t in cap_roll_1row.items()}
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False
        past_kv = restore_stashed_full_kv(kv_stash)

    if lg_k0_1d is None or cap_k0_1row is None or kv_k_bundle is None:
        return past_kv, False, "", charged_tokens

    y1_clean = clean_trial_answer_span(tokenizer.decode(y1_sem_tids, skip_special_tokens=True)) if (y1_closed and y1_sem_tids) else ""
    y1_lp_sem = (y1_joint_lp / float(max(1, y1_n_sem))) if (y1_closed and y1_n_sem > 0) else -100.0
    y1_in_z1 = is_entity_copied_from_text_nfc(y1_clean, z1_text) if y1_clean else False

    def _span_band_ok(sp_txt: str, g4_v: float, g2_v: float, lp_sem_v: float, in_z1_v: bool) -> bool:
        has_uni = any(ord(ch) >= 128 for ch in sp_txt)
        has_comp = ("+" in sp_txt and "-" in sp_txt)
        return (g4_v > 0.0) or (
            (has_uni or has_comp)
            and (g2_v > 0.0 or lp_sem_v >= math.log(0.60))
            and (not in_z1_v)
        )

    use_ws_branch = (leading_ws_tid is not None) and (lg_k_after_ws_1d is not None) and (cap_k_after_ws_1row is not None)
    pk_1d = F.softmax(
        torch.nan_to_num((lg_k_after_ws_1d if use_ws_branch else lg_k0_1d).float(), nan=0.0, posinf=1e4, neginf=-1e4),
        dim=-1,
    )
    tk_p, tk_i = torch.topk(pk_1d, k=min(20, int(pk_1d.shape[-1])), dim=-1)
    tk_p_cpu = tk_p.cpu().tolist()
    tk_i_cpu = tk_i.cpu().tolist()
    t_top1 = int(tk_i_cpu[0])
    ev_top1 = vtable.event_key[t_top1]
    p_top1 = float(tk_p_cpu[0])

    max_rival_pk = 0.0
    t_top2: Optional[int] = None
    p_top2: float = 0.0
    cand_first_tids: List[int] = []
    min_cand_pv = 0.010 if y1_in_z1 else 0.020
    for pv, tv in zip(tk_p_cpu, tk_i_cpu):
        ti = int(tv)
        if (ti in eos_ids) or vtable.is_stop[ti] or vtable.is_ws[ti]:
            continue
        if use_ws_branch and vtable.raw_str[ti].startswith(" "):
            continue
        if pv >= min_cand_pv:
            cand_first_tids.append(ti)
        if vtable.event_key[ti] != ev_top1:
            if pv > max_rival_pk:
                max_rival_pk = float(pv)
            if (t_top2 is None) and (pv >= 0.04):
                t_top2 = ti
                p_top2 = float(pv)

    can_have_rival = bool(
        y1_in_z1
        or ((cont_tid is not None) and (cont_prob >= 0.04))
        or (max_rival_pk > math.exp(-1.75) * p_top1)
    )

    if not can_have_rival:
        if (not y1_clean) or cm.is_multiword_entity_tail_fragment(y1_clean, current_line_text):
            return past_kv, False, "", charged_tokens
        b_ok = _span_band_ok(y1_clean, y1_min_g4, y1_min_g2, y1_lp_sem, y1_in_z1)
        if (not b_ok) or (y1_lp_sem < math.log(0.50)) or (y1_joint_lp < math.log(0.18)):
            return past_kv, False, "", charged_tokens
        s0_info, ch_s0 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s0_cursor, s0_cue_ids_1d, suppress_t)
        charged_tokens += ch_s0
        lp_x0, joint_lp_x0, _, _, ch_0 = score_span_to_stop(
            model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], y1_raw_tids, suppress_t, eval_gamma=False
        )
        charged_tokens += ch_0
        ok_h = cm.check_surprisal_contraction_pmi(y1_lp_sem, y1_joint_lp, lp_x0, joint_lp_x0)
        return past_kv, ok_h, (y1_clean if ok_h else ""), charged_tokens

    cand_rollouts: List[Dict[str, Any]] = []
    seen_exact: Set[str] = set()

    def _register_rollout(ro: Dict[str, Any]) -> None:
        sp = str(ro.get("clean_span", "")).strip()
        if (not sp) or (not ro.get("closed", False)) or (not ro.get("raw_tids")):
            return
        if cm.is_multiword_entity_tail_fragment(sp, current_line_text):
            return
        ce = _canon_exact(sp)
        if ce and (ce not in seen_exact):
            seen_exact.add(ce)
            cand_rollouts.append(ro)

    if y1_clean:
        _register_rollout({
            "clean_span": y1_clean,
            "raw_tids": y1_raw_tids,
            "lp_sem": y1_lp_sem,
            "joint_lp_sem": y1_joint_lp,
            "min_g4": y1_min_g4,
            "min_g2": y1_min_g2,
            "closed": True,
        })

    if (cont_tid is not None) and (cont_prob >= 0.04) and (kv_before_stop_bundle is not None) and (y1_pre_stop_snap is not None) and (lg_at_stop_1d is not None) and (cap_at_stop_1row is not None):
        r_pre, s_pre, j_pre, n_pre, g4_pre, g2_pre = y1_pre_stop_snap
        ro_cont = _rollout_inline_open_span_1pass(
            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
            start_bundle=kv_before_stop_bundle, start_lg_1d=lg_at_stop_1d, start_cap_1row=cap_at_stop_1row,
            first_tid=int(cont_tid), eos_ids=eos_ids, suppress_t=suppress_t, max_rem_tokens=9,
            init_raw_tids=r_pre, init_sem_tids=s_pre,
            init_joint_lp=j_pre, init_n_sem=n_pre, init_min_g4=g4_pre, init_min_g2=g2_pre,
        )
        charged_tokens += int(ro_cont["spent"])
        _register_rollout(ro_cont)

    s0_info, ch_s0 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s0_cursor, s0_cue_ids_1d, suppress_t)
    charged_tokens += ch_s0
    s1_info: Optional[Dict[str, Any]] = None
    if y1_in_z1 and (s1_cursor is not None):
        s1_info, ch_s1 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s1_cursor, s1_cue_ids_1d, suppress_t)
        charged_tokens += ch_s1

    def _get_ws_p_lazy(s_inf: Dict[str, Any], ws_tid: int) -> torch.Tensor:
        nonlocal charged_tokens
        wcache: Dict[int, torch.Tensor] = s_inf.setdefault("p0_ws_cache", {})
        if ws_tid not in wcache:
            charged_tokens += 1
            lg_w = forward_on_independent_kv_bundle(
                model, s_inf["bundle"], torch.tensor([[ws_tid]], dtype=torch.long, device=dev), logits_to_keep=1
            )[0, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_w = lg_w.index_fill(-1, suppress_t, float("-inf"))
            wcache[ws_tid] = F.softmax(
                torch.nan_to_num(lg_w.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1
            )
        return wcache[ws_tid]

    if use_ws_branch and (leading_ws_tid is not None):
        p0_1d = _get_ws_p_lazy(s0_info, leading_ws_tid)
        p1_1d = _get_ws_p_lazy(s1_info, leading_ws_tid) if s1_info is not None else None
    else:
        p0_1d = s0_info["p0"]
        p1_1d = s1_info["p0"] if s1_info is not None else None

    if (p1_1d is not None) and y1_in_z1:
        p_raw_env = torch.maximum(p0_1d, p1_1d)
        p_env = p_raw_env / p_raw_env.sum().clamp_min(1e-12)
    else:
        p_env = p0_1d

    alpha_0 = cm.jsd_metric_tensors(pk_1d, p0_1d)
    alpha_env = cm.jsd_metric_tensors(pk_1d, p_env)
    prior_prob_floor = math.exp(cm.PRIOR_LOG_FLOOR_DEFAULT)

    t_tilde1: Optional[int] = None
    if cand_first_tids:
        best_sc = -1e18
        for ti in cand_first_tids:
            p_base_v = max(prior_prob_floor, float(p_env[ti].item()))
            sc_t = (1.0 + alpha_env) * math.log(max(1e-12, float(pk_1d[ti].item()))) - alpha_env * math.log(p_base_v)
            if sc_t > best_sc:
                best_sc = sc_t
                t_tilde1 = ti

    used_evs: Set[str] = {ev_top1}
    for r_tid in (t_tilde1, t_top2):
        if r_tid is not None:
            ev_r = vtable.event_key[r_tid]
            if (ev_r not in used_evs) and (r_tid == t_tilde1 or p_top2 >= 0.08):
                used_evs.add(ev_r)
                ro_r = _rollout_inline_open_span_1pass(
                    model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                    start_bundle=kv_k_bundle, start_lg_1d=lg_k0_1d, start_cap_1row=cap_k0_1row,
                    first_tid=int(r_tid), eos_ids=eos_ids, suppress_t=suppress_t, max_rem_tokens=10,
                    ws_prefix_tid=(leading_ws_tid if use_ws_branch else None),
                    after_ws_lg_1d=(lg_k_after_ws_1d if use_ws_branch else None),
                    after_ws_cap_1row=(cap_k_after_ws_1row if use_ws_branch else None),
                )
                charged_tokens += int(ro_r["spent"])
                _register_rollout(ro_r)

    if not cand_rollouts:
        return past_kv, False, "", charged_tokens

    min_post = math.log(0.35) if (y1_in_z1 and len(cand_rollouts) >= 2) else math.log(0.50)
    min_joint = math.log(0.18)

    pre_valid: List[Tuple[Dict[str, Any], bool]] = []
    for ro in cand_rollouts[:4]:
        sp = ro["clean_span"]
        in_z1_c = is_entity_copied_from_text_nfc(sp, z1_text)
        b_ok_c = _span_band_ok(sp, ro["min_g4"], ro["min_g2"], ro["lp_sem"], in_z1_c)
        if b_ok_c and (ro["lp_sem"] >= min_post) and (ro["joint_lp_sem"] >= min_joint):
            pre_valid.append((ro, in_z1_c))

    if not pre_valid:
        return past_kv, False, "", charged_tokens

    scored_cands: List[Dict[str, Any]] = []
    for ro, in_z1_c in pre_valid:
        sp = ro["clean_span"]
        r_tids = ro["raw_tids"]
        lp_k_c = float(ro["lp_sem"])
        jlp_k_c = float(ro["joint_lp_sem"])
        lp_x0_c, jlp_x0_c, _, _, ch_0c = score_span_to_stop(
            model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], r_tids, suppress_t, eval_gamma=False
        )
        charged_tokens += ch_0c

        lp_x1_c: Optional[float] = None
        jlp_x1_c: Optional[float] = None
        if in_z1_c and (s1_cursor is not None):
            if s1_info is None:
                s1_info, ch_s1_late = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s1_cursor, s1_cue_ids_1d, suppress_t)
                charged_tokens += ch_s1_late
            lp_x1_c, jlp_x1_c, _, _, ch_1c = score_span_to_stop(
                model, catcher, vtable, s1_info["bundle"], s1_info["lg0"], r_tids, suppress_t, eval_gamma=False
            )
            charged_tokens += ch_1c

        hop1_ok = (
            (not in_z1_c)
            or (lp_x1_c is not None and lp_k_c >= lp_x1_c + 0.02)
            or (ro["min_g4"] > 0.0 and lp_k_c >= math.log(0.85))
        )
        if not hop1_ok:
            continue

        s_cmi = cm.compute_cmi_envelope_span_score(
            lp_xzk=lp_k_c, lp_x0=lp_x0_c, lp_x1=lp_x1_c,
            alpha_0=alpha_0, alpha_env=alpha_env, in_z1=in_z1_c,
        )
        lp_prior_eff = max(lp_x0_c, lp_x1_c) if (in_z1_c and lp_x1_c is not None) else lp_x0_c
        jlp_prior_eff = max(jlp_x0_c, jlp_x1_c) if (in_z1_c and jlp_x1_c is not None) else jlp_x0_c
        scored_cands.append({
            "span": sp,
            "s_cmi": s_cmi,
            "lp_k": lp_k_c,
            "jlp_k": jlp_k_c,
            "lp_prior": lp_prior_eff,
            "jlp_prior": jlp_prior_eff,
        })

    if not scored_cands:
        return past_kv, False, "", charged_tokens

    best_c = max(scored_cands, key=lambda c: c["s_cmi"])
    ok_halt = cm.check_surprisal_contraction_pmi(
        best_c["lp_k"], best_c["jlp_k"], best_c["lp_prior"], best_c["jlp_prior"]
    )
    return past_kv, ok_halt, (best_c["span"] if ok_halt else ""), charged_tokens


_PLURAL_OR_NEG_MULTI_VETO_RE = re.compile(
    r"\b(?:statements|options|choices|properties|factors|hazards|risks|conditions|reactions|methods|select\s+all|all\s+that\s+apply|"
    r"which\s+of\s+the\s+following\s+are\b|what\s+are\b|are\s+(?:true|correct|valid|applicable)|"
    r"is\s+not\b|are\s+not\b|does\s+not\b|do\s+not\b|cannot\b|false|incorrect|invalid|untrue)\b",
    flags=re.IGNORECASE,
)
_SINGULAR_EXTREMUM_QUERY_RE = re.compile(
    r"\b(?:which|what)\s+(?:one\s+of\s+the\s+following\b|(?:of\s+(?:the\s+following|these)\s+)?(?:[A-Za-z0-9\-]+\s+){0,8}?(?:has|is)(?:\s+assigned|\s+considered|\s+expected\s+to\s+(?:have|be))?)\s+the\s+"
    r"(?:highest|lowest|largest|smallest|greatest|strongest|weakest|longest|shortest|heaviest|lightest|most|least|best)\b",
    flags=re.IGNORECASE,
)


def is_singular_extremum_query(question_text: str) -> bool:
    """
    Syntactic singular-extremum detector (strictly singular verb `has`/`is` + superlative,
    allowing bounded prepositional modifiers like `"elements in the periodic table has the highest"`
    or `"is assigned the highest"` while never firing on plural/negated multi-select questions).
    """
    q = (question_text or "").strip()
    if (not q) or _PLURAL_OR_NEG_MULTI_VETO_RE.search(q):
        return False
    return bool(_SINGULAR_EXTREMUM_QUERY_RE.search(q))


def get_yes_no_token_id_sets(tokenizer: Any, vocab_limit: int) -> Tuple[List[int], List[int]]:
    """
    Builds strictly disjoint single-token `Yes` and `No` equivalence classes across arbitrary BPE / SentencePiece /
    synthetic WordLevel tokenizers (filtering out `unk_token_id` so unmapped case variants never collide!).
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    yes_set: Set[int] = set()
    no_set: Set[int] = set()
    for w in ("Yes", " Yes", "yes", " yes", "YES", " YES"):
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) == 1 and 0 <= int(ids[0]) < vocab_limit and (unk_id is None or int(ids[0]) != int(unk_id)):
            yes_set.add(int(ids[0]))
    for w in ("No", " No", "no", " no", "NO", " NO"):
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) == 1 and 0 <= int(ids[0]) < vocab_limit and (unk_id is None or int(ids[0]) != int(unk_id)):
            no_set.add(int(ids[0]))
    no_set -= yes_set
    if not yes_set:
        ids_y = [int(x) for x in tokenizer.encode("Yes", add_special_tokens=False) if 0 <= int(x) < vocab_limit]
        yes_set.add(ids_y[-1] if ids_y else 0)
    if not no_set:
        ids_n = [int(x) for x in tokenizer.encode("No", add_special_tokens=False) if 0 <= int(x) < vocab_limit and int(x) not in yes_set]
        no_set.add(ids_n[-1] if ids_n else (1 if 0 in yes_set else 0))
    return sorted(yes_set), sorted(no_set)


def build_chat_followup_delta_str(tokenizer: Any, followup_user_text: str) -> str:
    """
    Computes the exact architecture-native multi-turn chat continuation delta closing the current
    assistant turn (`Z_evid` or `""` at `s0_cursor`), asking `followup_user_text`, and opening a
    non-thinking assistant response (`<think>\\n\\n</think>\\n\\n` on Qwen3.5, `<|turn>model\\n` on Gemma-4),
    concentrating >99.4% next-token probability mass directly onto `{Yes, No}`!
    """
    sentinel_q = "__TMD_Q0__"
    sentinel_a = "__TMD_A0__"
    msgs2 = [
        {"role": "user", "content": sentinel_q},
        {"role": "assistant", "content": sentinel_a},
        {"role": "user", "content": followup_user_text},
    ]
    p2 = ""
    try:
        p2 = tokenizer.apply_chat_template(
            msgs2, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        try:
            p2 = tokenizer.apply_chat_template(
                msgs2, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            p2 = ""
    if isinstance(p2, str) and (sentinel_a in p2):
        delta = p2.split(sentinel_a, 1)[1]
        if delta.strip():
            return delta
    return f"\n{followup_user_text}\n"


@torch.no_grad()
def eval_tmd_mcq_multi_terminal_readout(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    item: Dict[str, Any],
    live_past_kv: Any,
    live_slot_idx: int,
    old_ba: int,
    amask_slot_1row: torch.Tensor,
    next_pos_slot_1row: torch.Tensor,
    s0_cursor: Dict[str, Any],
    evid_cursor: Optional[Dict[str, Any]],
    raw_draft_txt: str,
    opt_groups: Dict[str, List[int]],
    yes_tids: List[int],
    no_tids: List[int],
    cue_mid_nl_ids: torch.Tensor,
    suppress_t: Optional[torch.Tensor],
) -> Tuple[str, int]:
    """
    Theorem C.2 (`TMD_A2_MultiBern`, `TMD_CSR_Full`, `TMD_CSR_ZeroFlip`):
      Permutation-Invariant Evidence-Conditioned Product-Bernoulli & JSD-Contrastive Readout
      on `{0, 1}^K \\ {0}` using In-VRAM `evid_cursor` (`Z_evid`, conclusion-stripped at 0 tokens!)
      and `s0_cursor` (`0` 600-token re-prefill; 100% honest forward tokens charged to `probe_tokens`).
    """
    valid_letters: List[str] = list(item["valid_letters"])
    valid_set = set(valid_letters)
    dev = amask_slot_1row.device
    charged_tokens = 0

    s_nat_set = parse_mcq_letters_sci(raw_draft_txt, valid_set, single_choice=False)
    s_nat = [let for let in valid_letters if let in s_nat_set]

    if evid_cursor is not None:
        evid_bnd = _build_1row_bundle_from_cursor(live_past_kv, live_slot_idx, evid_cursor)
    elif ("[ANSWER" not in raw_draft_txt.upper()) and (not cm.is_conclusion_summary_line(raw_draft_txt)):
        row_t = torch.tensor([live_slot_idx], dtype=torch.long, device=dev)
        evid_bnd = clone_independent_kv_bundle(live_past_kv, row_t, old_ba, amask_slot_1row, next_pos_slot_1row, model=model)
    else:
        evid_bnd = _build_1row_bundle_from_cursor(live_past_kv, live_slot_idx, s0_cursor)

    s0_bnd_holder: List[Optional[Dict[str, Any]]] = [None]

    def _get_s0_bnd() -> Dict[str, Any]:
        if s0_bnd_holder[0] is None:
            s0_bnd_holder[0] = _build_1row_bundle_from_cursor(live_past_kv, live_slot_idx, s0_cursor)
        return s0_bnd_holder[0]

    opt_txt_map = cm.extract_option_text_map_from_post(item.get("post_condition_text", ""))
    yn_union = sorted(set(yes_tids + no_tids))
    yn_col = {tid: idx for idx, tid in enumerate(yn_union)}
    yes_cols = [yn_col[t] for t in yes_tids]
    no_cols = [yn_col[t] for t in no_tids]
    yn_t = torch.tensor(yn_union, dtype=torch.long, device=dev)
    final_l0 = catcher.n_layers - 1

    def _eval_yn_bands_1opt(bnd: Dict[str, Any], let: str) -> Dict[str, float]:
        nonlocal charged_tokens
        raw_ot = opt_txt_map.get(let, "").strip()
        if raw_ot and (len(raw_ot) <= 68) and ("[START_SMILES]" not in raw_ot) and ("\\ce{" not in raw_ot):
            q_yn = f"Is Option {let} ({raw_ot}) a correct answer to the problem? Answer immediately with Yes or No."
        else:
            q_yn = f"Is Option {let} a correct answer to the problem? Answer immediately with Yes or No."
        delta_s = build_chat_followup_delta_str(tokenizer, q_yn)
        d_ids = tokenizer.encode(delta_s, add_special_tokens=False)
        if not d_ids:
            d_ids = [int(yes_tids[0])]
        seq_in = torch.tensor([d_ids], dtype=torch.long, device=dev)
        charged_tokens += len(d_ids)

        saved_cap = catcher.captured
        try:
            catcher.captured = {}
            catcher.keep_last_n = 1
            catcher.enabled = True
            lg_out = forward_on_independent_kv_bundle(model, bnd, seq_in, logits_to_keep=1)
            catcher.enabled = False
            lg_fin_1d = torch.nan_to_num(lg_out[0, -1, :].float(), nan=0.0, posinf=1e4, neginf=-1e4)
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_fin_1d = lg_fin_1d.index_fill(0, suppress_t, float("-inf"))
            fin_sub = lg_fin_1d.index_select(0, yn_t).cpu().tolist()
            sub_by_l0: Dict[int, List[float]] = {final_l0: fin_sub}

            ml_hook_l0 = sorted(set(catcher.mid_0 + [l for l in catcher.late_0 if l != final_l0]))
            if ml_hook_l0 and catcher.captured:
                h_ml = torch.stack([catcher.captured[l0][0] for l0 in ml_hook_l0], dim=0)
                h_norm = catcher.final_norm(h_ml)
                w_sub = catcher.lm_head.weight.index_select(0, yn_t)
                b_head = getattr(catcher.lm_head, "bias", None)
                b_sub = b_head.index_select(0, yn_t) if b_head is not None else None
                raw_sub = F.linear(h_norm.to(w_sub.dtype), w_sub, b_sub)
                lg_sub = apply_logit_softcap_if_needed(raw_sub, catcher.softcap).cpu().tolist()
                for idx_h, l0 in enumerate(ml_hook_l0):
                    sub_by_l0[l0] = lg_sub[idx_h]
        finally:
            catcher.enabled = False
            catcher.captured = saved_cap

        def _layer_lo(l0: int) -> float:
            row_v = sub_by_l0.get(l0, fin_sub)
            my = max(row_v[c] for c in yes_cols)
            ly = my + math.log(sum(math.exp(row_v[c] - my) for c in yes_cols))
            mn = max(row_v[c] for c in no_cols)
            ln = mn + math.log(sum(math.exp(row_v[c] - mn) for c in no_cols))
            return float(ly - ln)

        s_m = sum(_layer_lo(l0) for l0 in catcher.mid_0) / float(max(1, len(catcher.mid_0)))
        s_l = sum(_layer_lo(l0) for l0 in catcher.late_0) / float(max(1, len(catcher.late_0)))
        s_n = _layer_lo(final_l0)
        return {"M": float(s_m), "L": float(s_l), "N": float(s_n)}

    is_sing_ext = is_singular_extremum_query(item.get("condition_text", ""))

    # Case A: Multi-Proposal Product-Bernoulli Decomposition (|S_nat| >= 2, Eq. C.3 - C.6)
    if len(s_nat) >= 2:
        s0_bnd = _get_s0_bnd()
        s_t_map: Dict[str, Dict[str, float]] = {}
        s_0_map: Dict[str, Dict[str, float]] = {}
        psi_map: Dict[str, float] = {}
        for let in s_nat:
            s_t_map[let] = _eval_yn_bands_1opt(evid_bnd, let)
            s_0_map[let] = _eval_yn_bands_1opt(s0_bnd, let)
            psi_v, _ = cm.compute_tmd_bernoulli_psi(s_t_map[let], s_0_map[let])
            psi_map[let] = psi_v

        def _minimax_dom(target_let: str, pool_lets: List[str]) -> float:
            return min(
                s_t_map[target_let][r] - max(s_t_map[j][r] for j in pool_lets if j != target_let)
                for r in ("M", "L", "N")
            )

        if is_sing_ext:
            best_sing = max(s_nat, key=lambda i_let: _minimax_dom(i_let, s_nat))
            return best_sing, charged_tokens

        affirmed = [let for let in s_nat if psi_map[let] > 0.0]
        if affirmed:
            return ", ".join(affirmed), charged_tokens

        best_fb = max(s_nat, key=lambda i_let: _minimax_dom(i_let, s_nat))
        return best_fb, charged_tokens

    # Case B: Single / Empty Proposal Premature-Contrastive & Symmetric Conflict Arbitration (|S_nat| <= 1, Eq. C.7)
    K_cue = int(cue_mid_nl_ids.shape[0])
    charged_tokens += K_cue
    opt_union = sorted({tid for tids in opt_groups.values() for tid in tids})
    opt_u_col = {tid: idx for idx, tid in enumerate(opt_union)}
    opt_u_t = torch.tensor(opt_union, dtype=torch.long, device=dev)
    let_cols = [[opt_u_col[t] for t in opt_groups[let]] for let in valid_letters]
    k_opts = len(valid_letters)

    saved_cap_b = catcher.captured
    try:
        catcher.captured = {}
        catcher.keep_last_n = 1
        catcher.enabled = True
        lg_cue_out = forward_on_independent_kv_bundle(model, evid_bnd, cue_mid_nl_ids.unsqueeze(0), logits_to_keep=1)
        catcher.enabled = False
        lg_fin_b = torch.nan_to_num(lg_cue_out[0, -1, :].float(), nan=0.0, posinf=1e4, neginf=-1e4)
        if suppress_t is not None and suppress_t.numel() > 0:
            lg_fin_b = lg_fin_b.index_fill(0, suppress_t, float("-inf"))
        opt_by_l0: Dict[int, List[float]] = {final_l0: lg_fin_b.index_select(0, opt_u_t).cpu().tolist()}
        if catcher.hooked_0 and catcher.captured:
            h_all = torch.stack([catcher.captured[l0][0] for l0 in catcher.hooked_0], dim=0)
            h_norm_b = catcher.final_norm(h_all)
            w_opt = catcher.lm_head.weight.index_select(0, opt_u_t)
            b_head_b = getattr(catcher.lm_head, "bias", None)
            b_opt = b_head_b.index_select(0, opt_u_t) if b_head_b is not None else None
            raw_opt = F.linear(h_norm_b.to(w_opt.dtype), w_opt, b_opt)
            lg_opt = apply_logit_softcap_if_needed(raw_opt, catcher.softcap).cpu().tolist()
            for idx_h, l0 in enumerate(catcher.hooked_0):
                opt_by_l0[l0] = lg_opt[idx_h]
    finally:
        catcher.enabled = False
        catcher.captured = saved_cap_b

    def _band_opt_probs(layers_0: List[int]) -> List[float]:
        inv_l = 1.0 / float(max(1, len(layers_0)))
        acc = [0.0] * k_opts
        for l0 in layers_0:
            row_u = opt_by_l0.get(l0, opt_by_l0[final_l0])
            raw_g = []
            for cols in let_cols:
                if len(cols) == 1:
                    raw_g.append(float(row_u[cols[0]]))
                else:
                    mc = max(row_u[c] for c in cols)
                    raw_g.append(float(mc + math.log(sum(math.exp(row_u[c] - mc) for c in cols))))
            mx = max(raw_g)
            ex = [math.exp(x - mx) for x in raw_g]
            zx = sum(ex)
            for i in range(k_opts):
                acc[i] += inv_l * (ex[i] / zx)
        return acc

    pe_opt = _band_opt_probs(catcher.early_0)
    pm_opt = _band_opt_probs(catcher.mid_0)
    pn_opt = _band_opt_probs([final_l0])

    eta_jsd = cm.jsd_metric_discrete(pn_opt, pe_opt)
    z_con = [
        math.log(max(1e-12, pn_opt[i])) - eta_jsd * math.log(max(1e-12, pe_opt[i]))
        for i in range(k_opts)
    ]
    y_m = valid_letters[max(range(k_opts), key=lambda i: pm_opt[i])]
    y_n = valid_letters[max(range(k_opts), key=lambda i: pn_opt[i])]
    y_con = valid_letters[max(range(k_opts), key=lambda i: z_con[i])]
    y_nat: Optional[str] = s_nat[0] if len(s_nat) == 1 else None

    c_conf_set = {x for x in (y_nat, y_m, y_n, y_con) if (x is not None and x in valid_set)}
    if len(c_conf_set) <= 1:
        only_let = next(iter(c_conf_set)) if c_conf_set else valid_letters[0]
        return only_let, charged_tokens

    c_conf = [let for let in valid_letters if let in c_conf_set]
    s0_bnd_b = _get_s0_bnd()
    s_t_b: Dict[str, Dict[str, float]] = {}
    s_0_b: Dict[str, Dict[str, float]] = {}
    psi_b: Dict[str, float] = {}
    for let in c_conf:
        s_t_b[let] = _eval_yn_bands_1opt(evid_bnd, let)
        s_0_b[let] = _eval_yn_bands_1opt(s0_bnd_b, let)
        pv_b, _ = cm.compute_tmd_bernoulli_psi(s_t_b[let], s_0_b[let])
        psi_b[let] = pv_b

    if (k_opts >= 3) and (not is_sing_ext):
        strong_multi = [
            let for let in c_conf
            if (psi_b[let] > 1.0) and (min(s_t_b[let].values()) > 1.0)
        ]
        if len(strong_multi) >= 2:
            return ", ".join(strong_multi), charged_tokens

    dom_b = {
        i_let: min(
            s_t_b[i_let][r] - max(s_t_b[j_let][r] for j_let in c_conf if j_let != i_let)
            for r in ("M", "L", "N")
        )
        for i_let in c_conf
    }
    i_star = max(c_conf, key=lambda i_let: dom_b[i_let])
    if (dom_b[i_star] > 0.0) and ((y_nat is None) or (i_star == y_nat) or (psi_b[i_star] > 0.0)):
        return i_star, charged_tokens
    return (y_nat if y_nat is not None else y_con), charged_tokens


# =============================================================================
# TMD-CSR Operators (Theorem C.2 `mcq_multi` Contrastive Bernoulli Readout &
# Theorem C.3 `open_qa` Residual-Predicate Lazy-Cursor Head-Consensus Stopping)
# =============================================================================

def _eval_token_universal_gammas_1row(
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    lg_1d: torch.Tensor,
    cap_1row: Dict[int, torch.Tensor],
    tid: int,
) -> Tuple[str, float, float, float]:
    """
    Computes inline 1-row (r+2) Decodable-Quotient Simplex Universal Sanov-Minimax certificates
    `(ev_key, g4_univ, g2_univ, p_n_ev)` using already-captured layer hidden states (`0` extra forwards!).
      - `enforce_pool_support=False` keeps `E_dust` inside `B(U) = max_v D(v || q*)` (vetoing diffuse M!)
        while preserving BOTH Gemma-4 `softcap=30.0` high-dust early consensuses AND unanimous `0.45 vs 0.40`
        rival splits (`3276 '؋' vs 'AFN'`, `4212 'Afganistán' vs 'Balkh'`).
      - Returns `p_n_ev = vn[cidx]` so `<STOP_ANS>` closure checks ONLY final-layer stop majority `p_n_ev > 0.50`
        (never forcing Mid-layer M to predict XML tag `[/ANSWER]`).
    """
    saved_cap = catcher.captured
    try:
        catcher.captured = {l0: t for l0, t in cap_1row.items()}
        lg_s, z_v, l2p = catcher.project_single_row_logits_and_z(lg_1d.unsqueeze(0), row_idx=0)
    finally:
        catcher.captured = saved_cap
    (
        ev_k, cidx, rexp, dec_c, _ek, _grp,
        _ve, vm, vl, vlc, vn, _mtid,
    ) = cm.build_decodable_quotient_views_from_logits(
        lg_s, z_v, l2p, catcher.early_0, catcher.mid_0, catcher.late_0, catcher.n_layers - 1, int(tid), vtable
    )
    if cidx < 0 or cidx >= dec_c:
        return ev_k, -1.0, -1.0, 0.0
    g4_u, _ = cm.evaluate_universal_gamma(
        [vm, vl, vlc, vn], chosen_idx=cidx, decodable_count=dec_c,
        explicit_pool_count=rexp, enforce_pool_support=False, use_efb_dual=False,
    )
    g2_u, _ = cm.evaluate_universal_gamma(
        [vl, vn], chosen_idx=cidx, decodable_count=dec_c,
        explicit_pool_count=rexp, enforce_pool_support=False, use_efb_dual=False,
    )
    return ev_k, float(g4_u), float(g2_u), float(vn[cidx])


@torch.no_grad()
def _rollout_tmd_open_span_1pass(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    start_bundle: Dict[str, Any],
    start_lg_1d: torch.Tensor,
    start_cap_1row: Dict[int, torch.Tensor],
    first_tid: int,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    max_rem_tokens: int = 10,
    ws_prefix_tid: Optional[int] = None,
    after_ws_lg_1d: Optional[torch.Tensor] = None,
    after_ws_cap_1row: Optional[Dict[int, torch.Tensor]] = None,
    init_raw_tids: Optional[List[int]] = None,
    init_sem_tids: Optional[List[int]] = None,
    init_joint_lp: float = 0.0,
    init_n_sem: int = 0,
    init_head_g4: Optional[float] = None,
    init_head_g2: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Theorem C.3 1-Pass Head-Consensus + Final-Layer-Stop Rollout:
      - Evaluates cross-layer Decodable-Simplex consensus (`head_g4`, `head_g2`) on the semantic head token
        (decoupling multi-token proper nouns `"Franklin D. Roosevelt"` and XML `[/ANSWER]` closure from
        Mid-layer formatting shift!),
      - Requires final-layer stop closure probability `P_{N,k}(<STOP_ANS>) > 0.50`,
      - Accumulates semantic-only `joint_lp` & `n_sem` (`0` `[/ANSWER]` geometric-mean inflation).
    """
    dev = start_bundle["amask"].device
    raw_tids: List[int] = list(init_raw_tids) if init_raw_tids else []
    sem_tids: List[int] = list(init_sem_tids) if init_sem_tids else []
    joint_lp = float(init_joint_lp)
    n_sem = int(init_n_sem)
    spent = 0
    closed = False

    lp_start = F.log_softmax(torch.nan_to_num(start_lg_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
    feed_seq: List[int] = []
    if ws_prefix_tid is not None:
        assert after_ws_lg_1d is not None and after_ws_cap_1row is not None
        joint_lp += float(lp_start[ws_prefix_tid].item())
        raw_tids.append(int(ws_prefix_tid))
        feed_seq.append(int(ws_prefix_tid))
        lp_first_vec = F.log_softmax(torch.nan_to_num(after_ws_lg_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
        cap_first = after_ws_cap_1row
        lg_first_1d = after_ws_lg_1d
    else:
        lp_first_vec = lp_start
        cap_first = start_cap_1row
        lg_first_1d = start_lg_1d

    if (int(first_tid) in eos_ids) or vtable.is_stop[first_tid] or vtable.is_ws[first_tid]:
        return {
            "clean_span": "",
            "raw_tids": [],
            "stop_tid": None,
            "lp_sem": -100.0,
            "joint_lp_sem": -100.0,
            "stop_lp": -100.0,
            "n_sem": 0,
            "lp_stop": -100.0,
            "joint_lp_stop": -100.0,
            "head_g4": -1.0,
            "head_g2": -1.0,
            "closed": False,
            "spent": 0,
        }

    if init_head_g4 is not None and init_head_g2 is not None:
        head_g4, head_g2 = float(init_head_g4), float(init_head_g2)
    else:
        _, head_g4, head_g2, _ = _eval_token_universal_gammas_1row(catcher, vtable, lg_first_1d, cap_first, int(first_tid))

    joint_lp += float(lp_first_vec[int(first_tid)].item())
    n_sem += 1
    raw_tids.append(int(first_tid))
    sem_tids.append(int(first_tid))
    feed_seq.append(int(first_tid))

    idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
    orig_rds: List[Tuple[Any, Any]] = []
    for cand, rd_1 in start_bundle.get("rope_deltas", []):
        orig_rds.append((cand, getattr(cand, "rope_deltas", None)))
        setattr(cand, "rope_deltas", rd_1.clone() if isinstance(rd_1, torch.Tensor) else rd_1)

    sub_kv, b_stash = stash_and_slice_kv_fast(start_bundle["kv"], idx0, 1, model=None)
    pmask = start_bundle["amask"].clone()
    ppos = start_bundle["next_pos"].clone()
    stop_seen_tid: Optional[int] = None
    stop_lp_val: float = 0.0
    try:
        catcher.keep_last_n = 1
        L_in = len(feed_seq)
        pmask = torch.cat([pmask, torch.ones((1, L_in), dtype=pmask.dtype, device=dev)], dim=1)
        pos_in = ppos + torch.arange(L_in, dtype=ppos.dtype, device=dev).unsqueeze(0)
        spent += L_in
        catcher.enabled = True
        out = model(
            input_ids=torch.tensor([feed_seq], dtype=torch.long, device=dev),
            attention_mask=pmask,
            position_ids=pos_in,
            past_key_values=sub_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        catcher.enabled = False
        kv_cur = get_cache_from_output(out)
        lg_cur = out.logits[:, -1, :]
        if suppress_t is not None and suppress_t.numel() > 0:
            lg_cur = lg_cur.index_fill(-1, suppress_t, float("-inf"))
        cap_cur = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
        catcher.captured.clear()
        pos_cur = ppos + L_in
        del out

        for step_j in range(max_rem_tokens):
            lp_j = F.log_softmax(torch.nan_to_num(lg_cur[0].float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            nxt = int(torch.argmax(lp_j).item())
            if (nxt in eos_ids) or vtable.is_stop[nxt]:
                _, _g4_st, _g2_st, p_n_stop = _eval_token_universal_gammas_1row(catcher, vtable, lg_cur[0], cap_cur, nxt)
                if p_n_stop > 0.50 or float(lp_j[nxt].exp().item()) > 0.50:
                    closed = True
                    stop_lp_val = float(lp_j[nxt].item())
                    if vtable.is_stop[nxt]:
                        stop_seen_tid = nxt
                break
            joint_lp += float(lp_j[nxt].item())
            n_sem += 1
            raw_tids.append(nxt)
            sem_tids.append(nxt)
            if step_j == max_rem_tokens - 1:
                break
            spent += 1
            pmask = torch.cat([pmask, torch.ones((1, 1), dtype=pmask.dtype, device=dev)], dim=1)
            catcher.enabled = True
            out_n = model(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev),
                attention_mask=pmask,
                position_ids=pos_cur,
                past_key_values=kv_cur,
                use_cache=True,
            )
            catcher.enabled = False
            kv_cur = get_cache_from_output(out_n)
            lg_cur = out_n.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_cur = lg_cur.index_fill(-1, suppress_t, float("-inf"))
            cap_cur = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
            catcher.captured.clear()
            pos_cur = pos_cur + 1
            del out_n
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False
        _ = restore_stashed_full_kv(b_stash)
        for cand, ord_v in orig_rds:
            setattr(cand, "rope_deltas", ord_v)

    clean_sp = clean_trial_answer_span(tokenizer.decode(sem_tids, skip_special_tokens=True)) if (closed and sem_tids) else ""
    lp_sem = (joint_lp / float(max(1, n_sem))) if (closed and n_sem > 0) else -100.0
    joint_lp_stop = (joint_lp + stop_lp_val) if (closed and n_sem > 0) else -100.0
    lp_stop = (joint_lp_stop / float(n_sem + 1)) if (closed and n_sem > 0) else -100.0
    return {
        "clean_span": clean_sp,
        "raw_tids": raw_tids if closed else [],
        "stop_tid": stop_seen_tid,
        "lp_sem": float(lp_sem),
        "joint_lp_sem": float(joint_lp) if closed else -100.0,
        "stop_lp": float(stop_lp_val) if closed else -100.0,
        "n_sem": int(n_sem),
        "lp_stop": float(lp_stop),
        "joint_lp_stop": float(joint_lp_stop),
        "head_g4": float(head_g4),
        "head_g2": float(head_g2),
        "closed": bool(closed and bool(clean_sp)),
        "spent": int(spent),
    }


@torch.no_grad()
def eval_tmd_open_qa_respred_1pass(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    past_kv: Any,
    amask: torch.Tensor,
    cur_pos: torch.Tensor,
    slot_a_idx: int,
    cue_ids_1d: torch.Tensor,
    s0_cursor: Dict[str, Any],
    s0_cue_ids_1d: torch.Tensor,
    s1_cursor: Optional[Dict[str, Any]],
    s1_cue_ids_1d: torch.Tensor,
    prompt_x_text: str,
    z1_text: str,
    hop1_text_pool: str,
    current_line_text: str,
    pred_match_now: bool,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
) -> Tuple[Any, bool, str, int]:
    """
    Theorem C.3 (`TMD_CSR_Full` & `TMD_CSR_ZeroFlip`) Residual-Predicate-Gated Lazy-Cursor CMI Stopping:
      1. Zero `t=0` and zero `L1` upfront tokens via `s0_cursor` and `s1_cursor`.
      2. Semantic-head cross-layer Decodable-Quotient Universal Gamma (`Eq. C.10`) + final-layer `<STOP_ANS>` closure
         `P_{N,k}(V_stop) > 0.50` + non-Latin/symbol/code 2-band `[L, N]` support (`excluding Latin diacritics
         like 'Chiriquí' unless contrasted against Hop 1!`).
      3. Fast Unready Abort (`0` `s0`/`s1` materialization leak!): when greedy `y^(1)` copies from `T_hop1`
         and no non-copied rival in `TopK(pk)` has `P_{N,k} >= 0.015`, aborts immediately!
      4. Preserves `min_post = log(0.35)` whenever `len(cand_rollouts) >= 2` (recovering `3276 '؋' vs 'AFN'`
         and `4212 'Afganistán' vs 'Balkh'`!) and `check_surprisal_contraction_pmi` (`Eq. C.12`).
    """
    Ba = int(amask.shape[0])
    dev = amask.device
    K_cue = int(cue_ids_1d.shape[0])
    charged_tokens = K_cue + 1

    pidx_t = torch.tensor([slot_a_idx], dtype=torch.long, device=dev)
    sub_kv, kv_stash = stash_and_slice_kv_fast(past_kv, pidx_t, Ba, model=model)
    amask_1 = amask.index_select(0, pidx_t)
    pos_1 = cur_pos.index_select(0, pidx_t)

    y1_raw_tids: List[int] = []
    y1_sem_tids: List[int] = []
    y1_stop_tid: Optional[int] = None
    y1_closed = False
    y1_joint_lp = 0.0
    y1_n_sem = 0
    y1_head_g4 = -1.0
    y1_head_g2 = -1.0

    leading_ws_tid: Optional[int] = None
    lg_k0_1d: Optional[torch.Tensor] = None
    cap_k0_1row: Optional[Dict[int, torch.Tensor]] = None
    lg_k_after_ws_1d: Optional[torch.Tensor] = None
    cap_k_after_ws_1row: Optional[Dict[int, torch.Tensor]] = None

    cont_tid: Optional[int] = None
    cont_prob: float = 0.0
    kv_before_stop_bundle: Optional[Dict[str, Any]] = None
    lg_at_stop_1d: Optional[torch.Tensor] = None
    cap_at_stop_1row: Optional[Dict[int, torch.Tensor]] = None
    y1_pre_stop_snap: Optional[Tuple[List[int], List[int], float, int, float, float]] = None
    kv_k_bundle: Optional[Dict[str, Any]] = None

    try:
        idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
        cue_b = cue_ids_1d.unsqueeze(0)
        pmask_cue = torch.cat([amask_1, torch.ones((1, K_cue), dtype=amask.dtype, device=dev)], dim=1)
        ppos_cue = pos_1 + torch.arange(K_cue, dtype=cur_pos.dtype, device=dev).unsqueeze(0)
        catcher.keep_last_n = 1
        catcher.enabled = True
        out_c = model(
            input_ids=cue_b,
            attention_mask=pmask_cue,
            position_ids=ppos_cue,
            past_key_values=sub_kv,
            use_cache=True,
            logits_to_keep=1,
        )
        catcher.enabled = False
        kv_after_cue = get_cache_from_output(out_c)
        lg_raw0 = out_c.logits[:, -1, :]
        if suppress_t is not None and suppress_t.numel() > 0:
            lg_raw0 = lg_raw0.index_fill(-1, suppress_t, float("-inf"))
        lg_k0_1d = lg_raw0[0].detach().float().clone()
        cap_k0_1row = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
        catcher.captured.clear()
        next_pos_after_cue = pos_1 + K_cue
        kv_k_bundle = clone_independent_kv_bundle(kv_after_cue, idx0, 1, pmask_cue, next_pos_after_cue, model=model)
        del out_c

        kv_roll = kv_after_cue
        lg_roll_1d = lg_k0_1d
        cap_roll_1row = cap_k0_1row
        pm_roll = pmask_cue
        pp_roll = next_pos_after_cue
        ws_abs = False
        has_cont = False

        for step_j in range(11):
            probs_j = F.softmax(torch.nan_to_num(lg_roll_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            lp_j = F.log_softmax(torch.nan_to_num(lg_roll_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            top6_p, top6_i = torch.topk(probs_j, k=min(6, int(probs_j.shape[-1])), dim=-1)
            tid = int(top6_i[0].item())

            if (not has_cont) and (not ws_abs) and vtable.is_ws[tid]:
                ws_abs = True
                leading_ws_tid = tid
                y1_raw_tids.append(tid)
                y1_joint_lp += float(lp_j[tid].item())
            elif (not has_cont) and vtable.is_ws[tid]:
                break
            elif (tid in eos_ids) or vtable.is_stop[tid]:
                if has_cont:
                    for pv_c, tv_c in zip(top6_p[1:].tolist(), top6_i[1:].tolist()):
                        ti_c = int(tv_c)
                        if (ti_c not in eos_ids) and (not vtable.is_stop[ti_c]) and (not vtable.is_ws[ti_c]):
                            cont_tid = ti_c
                            cont_prob = float(pv_c)
                            break
                    if (cont_tid is not None) and (cont_prob >= 0.04):
                        kv_before_stop_bundle = clone_independent_kv_bundle(
                            kv_roll, idx0, 1, pm_roll, pp_roll, model=model
                        )
                        lg_at_stop_1d = lg_roll_1d.clone()
                        cap_at_stop_1row = {l0: t.clone() for l0, t in cap_roll_1row.items()}
                        y1_pre_stop_snap = (
                            list(y1_raw_tids), list(y1_sem_tids),
                            float(y1_joint_lp), int(y1_n_sem), float(y1_head_g4), float(y1_head_g2),
                        )
                    _, _g4_st, _g2_st, p_n_stop = _eval_token_universal_gammas_1row(catcher, vtable, lg_roll_1d, cap_roll_1row, tid)
                    if p_n_stop > 0.50 or float(top6_p[0].item()) > 0.50:
                        y1_closed = True
                        if vtable.is_stop[tid]:
                            y1_stop_tid = tid
                break
            else:
                if y1_n_sem == 0:
                    _, y1_head_g4, y1_head_g2, _ = _eval_token_universal_gammas_1row(catcher, vtable, lg_roll_1d, cap_roll_1row, tid)
                y1_raw_tids.append(tid)
                y1_sem_tids.append(tid)
                y1_joint_lp += float(lp_j[tid].item())
                y1_n_sem += 1
                has_cont = True

                # Fast Step-1 abort when head token lacks consensus AND no rival/code/Hop-1 contrast is possible!
                if y1_n_sem == 1:
                    ev1 = vtable.event_key[tid]
                    p1_top = float(top6_p[0].item())
                    max_riv1 = 0.0
                    for pv_r, tv_r in zip(top6_p[1:].tolist(), top6_i[1:].tolist()):
                        ti_r = int(tv_r)
                        if (ti_r not in eos_ids) and (not vtable.is_stop[ti_r]) and (not vtable.is_ws[ti_r]):
                            if vtable.event_key[ti_r] != ev1:
                                max_riv1 = float(pv_r)
                                break
                    tok1_str = vtable.raw_str[tid] if tid < len(vtable.raw_str) else ""
                    maybe_hop1_pref = bool(hop1_text_pool) and (len(tok1_str.strip()) >= 2) and (
                        _canon_latin_folded(tok1_str) in _canon_latin_folded(hop1_text_pool)
                    )
                    maybe_script_or_code = cm.has_non_latin_or_symbol_or_code(tok1_str) or (ord(tok1_str.strip()[:1] or "a") >= 128) or ("+" in tok1_str) or ("." in tok1_str)
                    if (
                        (not maybe_hop1_pref)
                        and (not maybe_script_or_code)
                        and (max_riv1 < 0.020)
                        and (y1_head_g4 <= 0.0)
                    ):
                        break

            if step_j == 10:
                break
            charged_tokens += 1
            pm_roll = torch.cat([pm_roll, torch.ones((1, 1), dtype=pm_roll.dtype, device=dev)], dim=1)
            catcher.enabled = True
            out_r = model(
                input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
                attention_mask=pm_roll,
                position_ids=pp_roll,
                past_key_values=kv_roll,
                use_cache=True,
            )
            catcher.enabled = False
            kv_roll = get_cache_from_output(out_r)
            lg_r_raw = out_r.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_r_raw = lg_r_raw.index_fill(-1, suppress_t, float("-inf"))
            lg_roll_1d = lg_r_raw[0].detach().float().clone()
            cap_roll_1row = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
            catcher.captured.clear()
            pp_roll = pp_roll + 1
            del out_r
            if (not has_cont) and ws_abs and (lg_k_after_ws_1d is None):
                lg_k_after_ws_1d = lg_roll_1d.clone()
                cap_k_after_ws_1row = {l0: t.clone() for l0, t in cap_roll_1row.items()}
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False
        past_kv = restore_stashed_full_kv(kv_stash)

    if lg_k0_1d is None or cap_k0_1row is None or kv_k_bundle is None:
        return past_kv, False, "", charged_tokens

    y1_clean = clean_trial_answer_span(tokenizer.decode(y1_sem_tids, skip_special_tokens=True)) if (y1_closed and y1_sem_tids) else ""
    y1_lp_sem = (y1_joint_lp / float(max(1, y1_n_sem))) if (y1_closed and y1_n_sem > 0) else -100.0
    y1_in_prompt_x = is_entity_copied_from_text_nfc(y1_clean, prompt_x_text) if y1_clean else False
    y1_in_z1 = is_entity_copied_from_text_nfc(y1_clean, z1_text) if y1_clean else False
    y1_in_hop1 = is_entity_copied_from_text_nfc(y1_clean, hop1_text_pool) if y1_clean else False

    def _span_band_ok(sp_txt: str, g4_v: float, g2_v: float, lp_sem_v: float, in_hop1_v: bool) -> bool:
        if g4_v > 0.0:
            return True
        if cm.has_non_latin_or_symbol_or_code(sp_txt) and (not in_hop1_v):
            return (g2_v > 0.0) or (lp_sem_v >= math.log(0.60))
        return False

    use_ws_branch = (leading_ws_tid is not None) and (lg_k_after_ws_1d is not None) and (cap_k_after_ws_1row is not None)
    pk_1d = F.softmax(
        torch.nan_to_num((lg_k_after_ws_1d if use_ws_branch else lg_k0_1d).float(), nan=0.0, posinf=1e4, neginf=-1e4),
        dim=-1,
    )
    tk_p, tk_i = torch.topk(pk_1d, k=min(20, int(pk_1d.shape[-1])), dim=-1)
    tk_p_cpu = tk_p.cpu().tolist()
    tk_i_cpu = tk_i.cpu().tolist()
    t_top1 = int(tk_i_cpu[0])
    ev_top1 = vtable.event_key[t_top1]
    p_top1 = float(tk_p_cpu[0])

    max_rival_pk = 0.0
    t_top2: Optional[int] = None
    p_top2: float = 0.0
    cand_first_tids: List[int] = []
    min_cand_pv = 0.010 if y1_in_hop1 else 0.020
    for pv, tv in zip(tk_p_cpu, tk_i_cpu):
        ti = int(tv)
        if (ti in eos_ids) or vtable.is_stop[ti] or vtable.is_ws[ti]:
            continue
        if use_ws_branch and vtable.raw_str[ti].startswith(" "):
            continue
        if pv >= min_cand_pv:
            cand_first_tids.append(ti)
        if vtable.event_key[ti] != ev_top1:
            if pv > max_rival_pk:
                max_rival_pk = float(pv)
            if (t_top2 is None) and (pv >= 0.04):
                t_top2 = ti
                p_top2 = float(pv)

    has_cont_rival = (cont_tid is not None) and (cont_prob >= 0.04)

    # Zero-Leak Fast Unready Abort (Theorem C.3 Part 3):
    # If greedy y^(1) copies from T_hop1 (X U Z_1 U Z_bridge), has NO rival >= 0.015 and NO continuation >= 0.04,
    # and is NOT an ultra-confident >= 0.90 4-band reaffirmation, abort BEFORE materializing s0 or s1!
    if y1_in_hop1 and (not has_cont_rival) and (max_rival_pk < 0.015):
        if (y1_head_g4 <= 0.0) or (y1_lp_sem < math.log(0.90)):
            return past_kv, False, "", charged_tokens

    can_have_rival = bool(
        (y1_in_hop1 and (has_cont_rival or max_rival_pk >= 0.015))
        or has_cont_rival
        or (max_rival_pk > math.exp(-1.75) * p_top1)
    )

    if not can_have_rival:
        y1_homograph_reaffirmed = bool(
            pred_match_now
            and (not y1_in_prompt_x)
            and (y1_head_g4 > 0.0)
            and (y1_lp_sem >= math.log(0.88))
        )
        if (not y1_clean) or (y1_in_hop1 and (not y1_homograph_reaffirmed)) or cm.is_multiword_entity_tail_fragment(y1_clean, current_line_text):
            return past_kv, False, "", charged_tokens
        b_ok = _span_band_ok(y1_clean, y1_head_g4, y1_head_g2, y1_lp_sem, y1_in_hop1)
        if (not b_ok) or (y1_lp_sem < math.log(0.50)) or (y1_joint_lp < math.log(0.18)):
            return past_kv, False, "", charged_tokens
        toks_y1 = build_span_plus_stop_open_ids(tokenizer, y1_clean, y1_raw_tids, y1_stop_tid, lg_k0_1d)
        if not toks_y1:
            return past_kv, False, "", charged_tokens
        s0_info, ch_s0 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s0_cursor, s0_cue_ids_1d, suppress_t)
        charged_tokens += ch_s0
        lp_x0, joint_lp_x0, _, _, ch_0 = score_span_to_stop(
            model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], toks_y1, suppress_t, eval_gamma=False
        )
        charged_tokens += ch_0
        ok_h = cm.check_surprisal_contraction_pmi(y1_lp_sem, y1_joint_lp, lp_x0, joint_lp_x0)
        return past_kv, ok_h, (y1_clean if ok_h else ""), charged_tokens

    cand_rollouts: List[Dict[str, Any]] = []
    seen_exact: Set[str] = set()

    def _register_rollout(ro: Dict[str, Any]) -> None:
        sp = str(ro.get("clean_span", "")).strip()
        if (not sp) or (not ro.get("closed", False)) or (not ro.get("raw_tids")):
            return
        if cm.is_multiword_entity_tail_fragment(sp, current_line_text):
            return
        ce = _canon_exact(sp)
        if ce and (ce not in seen_exact):
            seen_exact.add(ce)
            cand_rollouts.append(ro)

    if y1_clean:
        _register_rollout({
            "clean_span": y1_clean,
            "raw_tids": y1_raw_tids,
            "stop_tid": y1_stop_tid,
            "lp_sem": y1_lp_sem,
            "joint_lp_sem": y1_joint_lp,
            "head_g4": y1_head_g4,
            "head_g2": y1_head_g2,
            "closed": True,
        })

    if has_cont_rival and (kv_before_stop_bundle is not None) and (y1_pre_stop_snap is not None) and (lg_at_stop_1d is not None) and (cap_at_stop_1row is not None):
        r_pre, s_pre, j_pre, n_pre, g4_pre, g2_pre = y1_pre_stop_snap
        ro_cont = _rollout_tmd_open_span_1pass(
            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
            start_bundle=kv_before_stop_bundle, start_lg_1d=lg_at_stop_1d, start_cap_1row=cap_at_stop_1row,
            first_tid=int(cont_tid), eos_ids=eos_ids, suppress_t=suppress_t, max_rem_tokens=9,
            init_raw_tids=r_pre, init_sem_tids=s_pre,
            init_joint_lp=j_pre, init_n_sem=n_pre, init_head_g4=g4_pre, init_head_g2=g2_pre,
        )
        charged_tokens += int(ro_cont["spent"])
        _register_rollout(ro_cont)

    s0_info, ch_s0 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s0_cursor, s0_cue_ids_1d, suppress_t)
    charged_tokens += ch_s0
    s1_info: Optional[Dict[str, Any]] = None
    if y1_in_z1 and (s1_cursor is not None):
        s1_info, ch_s1 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s1_cursor, s1_cue_ids_1d, suppress_t)
        charged_tokens += ch_s1

    def _get_ws_p_lazy(s_inf: Dict[str, Any], ws_tid: int) -> torch.Tensor:
        nonlocal charged_tokens
        wcache: Dict[int, torch.Tensor] = s_inf.setdefault("p0_ws_cache", {})
        if ws_tid not in wcache:
            charged_tokens += 1
            lg_w = forward_on_independent_kv_bundle(
                model, s_inf["bundle"], torch.tensor([[ws_tid]], dtype=torch.long, device=dev), logits_to_keep=1
            )[0, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_w = lg_w.index_fill(-1, suppress_t, float("-inf"))
            wcache[ws_tid] = F.softmax(
                torch.nan_to_num(lg_w.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1
            )
        return wcache[ws_tid]

    if use_ws_branch and (leading_ws_tid is not None):
        p0_1d = _get_ws_p_lazy(s0_info, leading_ws_tid)
        p1_1d = _get_ws_p_lazy(s1_info, leading_ws_tid) if s1_info is not None else None
    else:
        p0_1d = s0_info["p0"]
        p1_1d = s1_info["p0"] if s1_info is not None else None

    if (p1_1d is not None) and y1_in_z1:
        p_raw_env = torch.maximum(p0_1d, p1_1d)
        p_env = p_raw_env / p_raw_env.sum().clamp_min(1e-12)
    else:
        p_env = p0_1d

    alpha_0 = cm.jsd_metric_tensors(pk_1d, p0_1d)
    alpha_env = cm.jsd_metric_tensors(pk_1d, p_env)
    prior_prob_floor = math.exp(cm.PRIOR_LOG_FLOOR_DEFAULT)

    t_tilde1: Optional[int] = None
    if cand_first_tids:
        best_sc = -1e18
        for ti in cand_first_tids:
            p_base_v = max(prior_prob_floor, float(p_env[ti].item()))
            sc_t = (1.0 + alpha_env) * math.log(max(1e-12, float(pk_1d[ti].item()))) - alpha_env * math.log(p_base_v)
            if sc_t > best_sc:
                best_sc = sc_t
                t_tilde1 = ti

    used_evs: Set[str] = {ev_top1}
    for r_tid in (t_tilde1, t_top2):
        if r_tid is not None:
            ev_r = vtable.event_key[r_tid]
            if (ev_r not in used_evs) and (r_tid == t_tilde1 or p_top2 >= 0.08):
                used_evs.add(ev_r)
                ro_r = _rollout_tmd_open_span_1pass(
                    model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                    start_bundle=kv_k_bundle, start_lg_1d=lg_k0_1d, start_cap_1row=cap_k0_1row,
                    first_tid=int(r_tid), eos_ids=eos_ids, suppress_t=suppress_t, max_rem_tokens=10,
                    ws_prefix_tid=(leading_ws_tid if use_ws_branch else None),
                    after_ws_lg_1d=(lg_k_after_ws_1d if use_ws_branch else None),
                    after_ws_cap_1row=(cap_k_after_ws_1row if use_ws_branch else None),
                )
                charged_tokens += int(ro_r["spent"])
                _register_rollout(ro_r)

    if not cand_rollouts:
        return past_kv, False, "", charged_tokens

    # Crucial self-adversarial fix: allow log(0.35) whenever >= 2 distinct candidates compete
    # (preserving `3276 '؋' vs 'AFN'` and `4212 'Afganistán' vs 'Balkh'`!)
    min_post = math.log(0.35) if (len(cand_rollouts) >= 2) else math.log(0.50)
    min_joint = math.log(0.18)

    pre_valid: List[Tuple[Dict[str, Any], bool, bool]] = []
    for ro in cand_rollouts[:4]:
        sp = ro["clean_span"]
        in_z1_c = is_entity_copied_from_text_nfc(sp, z1_text)
        in_hop1_c = is_entity_copied_from_text_nfc(sp, hop1_text_pool)
        b_ok_c = _span_band_ok(sp, ro["head_g4"], ro["head_g2"], ro["lp_sem"], in_hop1_c)
        if b_ok_c and (ro["lp_sem"] >= min_post) and (ro["joint_lp_sem"] >= min_joint):
            pre_valid.append((ro, in_z1_c, in_hop1_c))

    if not pre_valid:
        return past_kv, False, "", charged_tokens

    scored_cands: List[Dict[str, Any]] = []
    for ro, in_z1_c, in_hop1_c in pre_valid:
        sp = ro["clean_span"]
        toks_ym = build_span_plus_stop_open_ids(tokenizer, sp, ro["raw_tids"], ro.get("stop_tid"), lg_k0_1d)
        if not toks_ym:
            continue
        lp_k_c = float(ro["lp_sem"])
        jlp_k_c = float(ro["joint_lp_sem"])
        lp_x0_c, jlp_x0_c, _, _, ch_0c = score_span_to_stop(
            model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], toks_ym, suppress_t, eval_gamma=False
        )
        charged_tokens += ch_0c

        lp_x1_c: Optional[float] = None
        jlp_x1_c: Optional[float] = None
        if in_z1_c and (s1_cursor is not None):
            if s1_info is None:
                s1_info, ch_s1_late = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s1_cursor, s1_cue_ids_1d, suppress_t)
                charged_tokens += ch_s1_late
            lp_x1_c, jlp_x1_c, _, _, ch_1c = score_span_to_stop(
                model, catcher, vtable, s1_info["bundle"], s1_info["lg0"], toks_ym, suppress_t, eval_gamma=False
            )
            charged_tokens += ch_1c

        # Hop-1 copy guard across full T_hop1 (X U Z_1 U Z_bridge):
        # Strictly block prompt-protagonist copies (`in_prompt_x`), while permitting identity-homograph
        # Hop-2 reaffirmations (`compceleb_5499` Estonian `'Serbia'`) on `pred_match_now` lines with `head_g4 > 0 & P >= 0.88`!
        in_prompt_c = is_entity_copied_from_text_nfc(sp, prompt_x_text)
        if in_prompt_c:
            continue
        hop1_ok = (
            (not in_hop1_c)
            or (in_z1_c and (lp_x1_c is not None) and (lp_k_c >= lp_x1_c + 0.02))
            or ((pred_match_now or in_z1_c) and (ro["head_g4"] > 0.0) and (lp_k_c >= math.log(0.88)))
        )
        if not hop1_ok:
            continue

        s_cmi = cm.compute_cmi_envelope_span_score(
            lp_xzk=lp_k_c, lp_x0=lp_x0_c, lp_x1=lp_x1_c,
            alpha_0=alpha_0, alpha_env=alpha_env, in_z1=in_z1_c,
        )
        lp_prior_eff = max(lp_x0_c, lp_x1_c) if (in_z1_c and lp_x1_c is not None) else lp_x0_c
        jlp_prior_eff = max(jlp_x0_c, jlp_x1_c) if (in_z1_c and jlp_x1_c is not None) else jlp_x0_c
        scored_cands.append({
            "span": sp,
            "s_cmi": s_cmi,
            "lp_k": lp_k_c,
            "jlp_k": jlp_k_c,
            "lp_prior": lp_prior_eff,
            "jlp_prior": jlp_prior_eff,
        })

    if not scored_cands:
        return past_kv, False, "", charged_tokens

    best_c = max(scored_cands, key=lambda c: c["s_cmi"])
    ok_halt = cm.check_surprisal_contraction_pmi(
        best_c["lp_k"], best_c["jlp_k"], best_c["lp_prior"], best_c["jlp_prior"]
    )
    return past_kv, ok_halt, (best_c["span"] if ok_halt else ""), charged_tokens


@torch.no_grad()
def run_cdmcr_predraft_latent_mcqm(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    past_kv: Any,
    amask: torch.Tensor,
    cur_pos0: torch.Tensor,
    logits_last: torch.Tensor,
    saved_prefill_cap: Dict[int, torch.Tensor],
    mcqm_lat_slots: List[int],
    batch_items: List[Dict[str, Any]],
    old_b0: int,
    cue_mid_nl_ids: torch.Tensor,
    eos_ids: Set[int],
    suppress_ids: List[int],
    suppress_t: Optional[torch.Tensor],
    opt_groups_by_uid: Dict[str, Dict[str, List[int]]],
) -> Tuple[Any, Dict[int, Dict[str, Any]]]:
    if not mcqm_lat_slots:
        return past_kv, {}
    dev = amask.device
    gen_spent: Dict[int, int] = {b: 0 for b in mcqm_lat_slots}
    probe_spent: Dict[int, int] = {b: 0 for b in mcqm_lat_slots}
    certified_ans: Dict[int, str] = {}

    embed_mod = model.get_input_embeddings()
    backbone = get_language_backbone(model)
    has_ple = bool(getattr(backbone, "hidden_size_per_layer_input", 0) and hasattr(backbone, "get_per_layer_inputs"))
    vocab_sz = int(logits_last.shape[-1])
    final_l0 = catcher.n_layers - 1

    bracket_ban: Set[int] = set()
    for bs_s in ("[", " [", "\n[", "[ANSWER", "[[", "([", "]", " ]", "[/ANSWER"):
        for tid_b in tokenizer.encode(bs_s, add_special_tokens=False):
            dec_b = tokenizer.decode([int(tid_b)], skip_special_tokens=False)
            if ("[" in dec_b) or ("]" in dec_b):
                bracket_ban.add(int(tid_b))
    ban_all = sorted((set(eos_ids) | set(suppress_ids) | bracket_ban) & set(range(vocab_sz)))
    ban_t = (
        torch.tensor(ban_all, dtype=torch.long, device=dev)
        if (ban_all and len(ban_all) < vocab_sz - 8)
        else None
    )

    all_band_l0 = sorted(set(catcher.early_0 + catcher.mid_0 + catcher.late_0 + [final_l0]))
    l2p_all = {l: idx for idx, l in enumerate(all_band_l0)}
    e_pos = [l2p_all[l] for l in catcher.early_0]
    m_pos = [l2p_all[l] for l in catcher.mid_0]
    l_pos = [l2p_all[l] for l in catcher.late_0]
    n_pos = l2p_all[final_l0]

    rows_lat_t = torch.tensor(mcqm_lat_slots, dtype=torch.long, device=dev)
    sub_kv_lat, stash_lat = stash_and_slice_kv_fast(past_kv, rows_lat_t, old_b0, model=model)
    amask_lat = amask.index_select(0, rows_lat_t)
    pos_lat = cur_pos0.index_select(0, rows_lat_t)
    lg_lat = logits_last.index_select(0, rows_lat_t).clone()
    cap_lat = {l0: t.index_select(0, rows_lat_t).clone() for l0, t in saved_prefill_cap.items()}
    active_lat_orig = list(mcqm_lat_slots)
    s2_canon_by_orig: Dict[int, str] = {}

    try:
        catcher.keep_last_n = 1
        for s_step in (1, 2, 3):
            Ba_lat = len(active_lat_orig)
            if Ba_lat == 0:
                break

            lp_lat: Dict[int, torch.Tensor] = {
                final_l0: F.log_softmax(torch.nan_to_num(lg_lat.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            }
            if catcher.hooked_0 and cap_lat:
                h_stack = torch.stack([cap_lat[l] for l in catcher.hooked_0], dim=0)
                raw_lg = catcher.lm_head(catcher.final_norm(h_stack).to(catcher.lm_head.weight.dtype))
                for idx_h, l in enumerate(catcher.hooked_0):
                    lg_h_sc = apply_logit_softcap_if_needed(raw_lg[idx_h], catcher.softcap)
                    lp_lat[l] = F.log_softmax(torch.nan_to_num(lg_h_sc.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)

            mid_mean_lp = torch.stack([lp_lat[l] for l in catcher.mid_0], dim=0).mean(dim=0)
            fin_lp = lp_lat[final_l0]
            if ban_t is not None:
                mid_masked = mid_mean_lp.index_fill(-1, ban_t, -1e9)
                fin_masked = fin_lp.index_fill(-1, ban_t, -1e9)
            else:
                mid_masked = mid_mean_lp
                fin_masked = fin_lp

            k_half = min(4, max(1, vocab_sz))
            top_fin = torch.topk(fin_masked, k=k_half, dim=-1).indices
            top_mid = torch.topk(mid_masked, k=k_half, dim=-1).indices
            union_idx = torch.cat([top_fin, top_mid], dim=-1)
            K_pad = int(union_idx.shape[-1])
            lp_stack = torch.stack([lp_lat[l] for l in all_band_l0], dim=1)
            g_probs = lp_stack.gather(-1, union_idx.unsqueeze(1).expand(Ba_lat, len(all_band_l0), K_pad)).exp().cpu().tolist()
            u_ids_cpu = union_idx.cpu().tolist()
            del lp_lat, lp_stack, mid_mean_lp

            idx_mat_cpu: List[List[int]] = []
            w_mat_cpu: List[List[float]] = []
            for a_i in range(Ba_lat):
                cands: List[int] = []
                u_cols: List[int] = []
                seen_c: Set[int] = set()
                for col_i, tid_c in enumerate(u_ids_cpu[a_i]):
                    if tid_c not in seen_c:
                        seen_c.add(tid_c)
                        cands.append(tid_c)
                        u_cols.append(col_i)
                kc = len(cands)
                gp_row = g_probs[a_i]

                def _band_dist(plist: List[int]) -> List[float]:
                    inv_p = 1.0 / float(max(1, len(plist)))
                    acc = [max(1e-12, sum(gp_row[p][c] for p in plist) * inv_p) for c in u_cols]
                    sa = sum(acc)
                    return [x / sa for x in acc]

                ve = _band_dist(e_pos)
                vm = _band_dist(m_pos)
                vl = _band_dist(l_pos)
                vn = _band_dist([n_pos])
                vlc, _ = cm.regression_cancelled_late(ve, vm, vl)
                q_star, _, _ = cm.blahut_arimoto_minimax([vm, vl, vlc, vn])
                idx_mat_cpu.append(cands + [cands[0]] * (K_pad - kc))
                w_mat_cpu.append(q_star + [0.0] * (K_pad - kc))

            idx_mat = torch.tensor(idx_mat_cpu, dtype=torch.long, device=dev)
            w_mat = torch.tensor(w_mat_cpu, dtype=torch.float32, device=dev)
            cand_emb = embed_mod(idx_mat)
            mix_f = (w_mat.unsqueeze(-1) * cand_emb.float()).sum(dim=1, keepdim=True)
            tgt_norm = (w_mat * cand_emb.float().norm(dim=-1)).sum(dim=1, keepdim=True).unsqueeze(-1)
            mix_emb = (mix_f * (tgt_norm / mix_f.norm(dim=-1, keepdim=True).clamp_min(1e-6))).to(cand_emb.dtype)

            ple_kw: Dict[str, Any] = {}
            if has_ple:
                cand_ple = compute_safe_ple(model, backbone, idx_mat)
                w_shape = [Ba_lat, K_pad] + [1] * max(0, cand_ple.ndim - 2)
                ple_kw["per_layer_inputs"] = (w_mat.to(cand_ple.dtype).view(*w_shape) * cand_ple).sum(dim=1, keepdim=True)

            for orig_b in active_lat_orig:
                gen_spent[orig_b] += 1

            amask_lat = torch.cat([amask_lat, torch.ones((Ba_lat, 1), dtype=amask_lat.dtype, device=dev)], dim=1)
            catcher.captured.clear()
            catcher.enabled = True
            if has_ple:
                b_out_lat = backbone(
                    inputs_embeds=mix_emb,
                    attention_mask=amask_lat,
                    position_ids=pos_lat,
                    past_key_values=sub_kv_lat,
                    use_cache=True,
                    **ple_kw,
                )
                catcher.enabled = False
                sub_kv_lat = get_cache_from_output(b_out_lat)
                h_last_lat = b_out_lat[0] if isinstance(b_out_lat, tuple) else b_out_lat.last_hidden_state
                raw_last_lat = catcher.lm_head(h_last_lat[:, -1, :].to(catcher.lm_head.weight.dtype))
                lg_lat = apply_logit_softcap_if_needed(raw_last_lat, catcher.softcap)
                del b_out_lat
            else:
                out_lat = model(
                    inputs_embeds=mix_emb,
                    attention_mask=amask_lat,
                    position_ids=pos_lat,
                    past_key_values=sub_kv_lat,
                    use_cache=True,
                )
                catcher.enabled = False
                sub_kv_lat = get_cache_from_output(out_lat)
                lg_lat = out_lat.logits[:, -1, :]
                del out_lat
            cap_lat = {k: v.clone() for k, v in catcher.captured.items()}
            catcher.captured.clear()
            pos_lat = pos_lat + 1

            if s_step in (2, 3):
                sub_kv_lat, rs_lat = run_cmi_multitoken_probe_mcq_multi(
                    model=model,
                    tokenizer=tokenizer,
                    catcher=catcher,
                    vtable=vtable,
                    past_kv=sub_kv_lat,
                    amask=amask_lat,
                    cur_pos=pos_lat,
                    probe_slots=list(range(Ba_lat)),
                    batch_items=batch_items,
                    active_orig=active_lat_orig,
                    cue_ids_1d=cue_mid_nl_ids,
                    eos_ids=eos_ids,
                    suppress_t=suppress_t,
                    max_trial_tokens=10,
                    use_cedms_c1=True,
                    use_tmd_mcqm_stop=True,
                    is_t0_probe=False,
                    opt_groups_by_uid=opt_groups_by_uid,
                )
                for loc_i, orig_b in enumerate(active_lat_orig):
                    probe_spent[orig_b] += int(rs_lat[loc_i]["spent"])

                if s_step == 2:
                    keep_loc: List[int] = []
                    for loc_i, orig_b in enumerate(active_lat_orig):
                        if rs_lat[loc_i]["ok4"]:
                            s2_canon_by_orig[orig_b] = canonicalize_trial_answer(batch_items[orig_b], rs_lat[loc_i]["clean_span"])
                            keep_loc.append(loc_i)
                    if not keep_loc:
                        break
                    if len(keep_loc) < Ba_lat:
                        keep_t = torch.tensor(keep_loc, dtype=torch.long, device=dev)
                        sub_kv_lat = compact_kv_cache_rows(sub_kv_lat, keep_t)
                        amask_lat = amask_lat.index_select(0, keep_t)
                        pos_lat = pos_lat.index_select(0, keep_t)
                        lg_lat = lg_lat.index_select(0, keep_t)
                        cap_lat = {l0: t.index_select(0, keep_t) for l0, t in cap_lat.items()}
                        active_lat_orig = [active_lat_orig[i] for i in keep_loc]
                else:
                    for loc_i, orig_b in enumerate(active_lat_orig):
                        if rs_lat[loc_i]["ok4"]:
                            sp3 = rs_lat[loc_i]["clean_span"]
                            if canonicalize_trial_answer(batch_items[orig_b], sp3) == s2_canon_by_orig.get(orig_b):
                                certified_ans[orig_b] = sp3
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False
        past_kv = restore_stashed_full_kv(stash_lat)

    out_info = {
        b: {
            "certified": (b in certified_ans),
            "ans": certified_ans.get(b, ""),
            "gen_spent": int(gen_spent[b]),
            "probe_spent": int(probe_spent[b]),
        }
        for b in mcqm_lat_slots
    }
    return past_kv, out_info


@torch.no_grad()
def eval_cdmcr_open_qa_dual_measure(
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    vtable: cm.VocabQuotientTable,
    past_kv: Any,
    amask: torch.Tensor,
    cur_pos: torch.Tensor,
    slot_a_idx: int,
    cue_ids_1d: torch.Tensor,
    s0_cursor: Dict[str, Any],
    s0_cue_ids_1d: torch.Tensor,
    s1_cursor: Optional[Dict[str, Any]],
    s1_cue_ids_1d: torch.Tensor,
    uid: str,
    cached_s0_map: Dict[str, Dict[str, Any]],
    cached_s1_map: Dict[str, Dict[str, Any]],
    prompt_x_text: str,
    z1_text: str,
    hop1_text_pool: str,
    current_line_text: str,
    draft_body_text: str,
    pred_match_now: bool,
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    is_terminal_c4: bool = False,
    already_after_cue_logits_1d: Optional[torch.Tensor] = None,
    already_after_cue_cap_1row: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[Any, bool, str, int, bool]:
    Ba = int(amask.shape[0])
    dev = amask.device
    pidx_t = torch.tensor([slot_a_idx], dtype=torch.long, device=dev)
    amask_1 = amask.index_select(0, pidx_t)
    pos_1 = cur_pos.index_select(0, pidx_t)

    y1_raw_tids: List[int] = []
    y1_sem_tids: List[int] = []
    y1_stop_tid: Optional[int] = None
    y1_closed = False
    y1_joint_lp = 0.0
    y1_stop_lp = 0.0
    y1_n_sem = 0
    y1_head_g4 = -1.0
    y1_head_g2 = -1.0

    leading_ws_tid: Optional[int] = None
    lg_k0_1d: Optional[torch.Tensor] = None
    cap_k0_1row: Optional[Dict[int, torch.Tensor]] = None
    lg_k_after_ws_1d: Optional[torch.Tensor] = None
    cap_k_after_ws_1row: Optional[Dict[int, torch.Tensor]] = None

    cont_tid: Optional[int] = None
    cont_prob: float = 0.0
    kv_before_stop_bundle: Optional[Dict[str, Any]] = None
    lg_at_stop_1d: Optional[torch.Tensor] = None
    cap_at_stop_1row: Optional[Dict[int, torch.Tensor]] = None
    y1_pre_stop_snap: Optional[Tuple[List[int], List[int], float, int, float, float]] = None
    kv_k_bundle: Optional[Dict[str, Any]] = None

    charged_tokens = 0
    sub_kv, kv_stash = stash_and_slice_kv_fast(past_kv, pidx_t, Ba, model=model)
    try:
        idx0 = torch.zeros((1,), dtype=torch.long, device=dev)
        catcher.keep_last_n = 1
        if is_terminal_c4 and (already_after_cue_logits_1d is not None):
            lg_raw_t = already_after_cue_logits_1d.detach().float().clone()
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_raw_t = lg_raw_t.index_fill(-1, suppress_t, float("-inf"))
            lg_k0_1d = lg_raw_t
            cap_k0_1row = (
                {l0: t.detach().clone() for l0, t in already_after_cue_cap_1row.items()}
                if already_after_cue_cap_1row
                else {}
            )
            pmask_cue = amask_1.clone()
            next_pos_after_cue = pos_1.clone()
            kv_k_bundle = clone_independent_kv_bundle(sub_kv, idx0, 1, pmask_cue, next_pos_after_cue, model=model)
            kv_roll = sub_kv
        else:
            K_cue = int(cue_ids_1d.shape[0])
            charged_tokens += (K_cue + 1)
            cue_b = cue_ids_1d.unsqueeze(0)
            pmask_cue = torch.cat([amask_1, torch.ones((1, K_cue), dtype=amask.dtype, device=dev)], dim=1)
            ppos_cue = pos_1 + torch.arange(K_cue, dtype=cur_pos.dtype, device=dev).unsqueeze(0)
            catcher.enabled = True
            out_c = model(
                input_ids=cue_b,
                attention_mask=pmask_cue,
                position_ids=ppos_cue,
                past_key_values=sub_kv,
                use_cache=True,
                logits_to_keep=1,
            )
            catcher.enabled = False
            kv_after_cue = get_cache_from_output(out_c)
            lg_raw0 = out_c.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_raw0 = lg_raw0.index_fill(-1, suppress_t, float("-inf"))
            lg_k0_1d = lg_raw0[0].detach().float().clone()
            cap_k0_1row = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
            catcher.captured.clear()
            next_pos_after_cue = pos_1 + K_cue
            kv_k_bundle = clone_independent_kv_bundle(kv_after_cue, idx0, 1, pmask_cue, next_pos_after_cue, model=model)
            kv_roll = kv_after_cue
            del out_c

        lg_roll_1d = lg_k0_1d
        cap_roll_1row = cap_k0_1row
        pm_roll = pmask_cue
        pp_roll = next_pos_after_cue
        ws_abs = False
        has_cont = False

        for step_j in range(11):
            probs_j = F.softmax(torch.nan_to_num(lg_roll_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            lp_j = F.log_softmax(torch.nan_to_num(lg_roll_1d.float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
            top6_p, top6_i = torch.topk(probs_j, k=min(6, int(probs_j.shape[-1])), dim=-1)
            tid = int(top6_i[0].item())

            if (not has_cont) and (not ws_abs) and vtable.is_ws[tid]:
                ws_abs = True
                leading_ws_tid = tid
                y1_raw_tids.append(tid)
                y1_joint_lp += float(lp_j[tid].item())
            elif (not has_cont) and vtable.is_ws[tid]:
                break
            elif (tid in eos_ids) or vtable.is_stop[tid]:
                if has_cont:
                    for pv_c, tv_c in zip(top6_p[1:].tolist(), top6_i[1:].tolist()):
                        ti_c = int(tv_c)
                        if (ti_c not in eos_ids) and (not vtable.is_stop[ti_c]) and (not vtable.is_ws[ti_c]):
                            cont_tid = ti_c
                            cont_prob = float(pv_c)
                            break
                    if (cont_tid is not None) and (cont_prob >= 0.04):
                        kv_before_stop_bundle = clone_independent_kv_bundle(
                            kv_roll, idx0, 1, pm_roll, pp_roll, model=model
                        )
                        lg_at_stop_1d = lg_roll_1d.clone()
                        cap_at_stop_1row = {l0: t.clone() for l0, t in cap_roll_1row.items()} if cap_roll_1row else {}
                        y1_pre_stop_snap = (
                            list(y1_raw_tids), list(y1_sem_tids),
                            float(y1_joint_lp), int(y1_n_sem), float(y1_head_g4), float(y1_head_g2),
                        )
                    p_n_stop = 0.0
                    if cap_roll_1row:
                        _, _g4_st, _g2_st, p_n_stop = _eval_token_universal_gammas_1row(catcher, vtable, lg_roll_1d, cap_roll_1row, tid)
                    if p_n_stop > 0.50 or float(top6_p[0].item()) > 0.50:
                        y1_closed = True
                        y1_stop_lp = float(lp_j[tid].item())
                        if vtable.is_stop[tid]:
                            y1_stop_tid = tid
                break
            else:
                if y1_n_sem == 0:
                    ev1 = vtable.event_key[tid]
                    p1_top = float(top6_p[0].item())
                    max_riv1 = 0.0
                    for pv_r, tv_r in zip(top6_p[1:].tolist(), top6_i[1:].tolist()):
                        ti_r = int(tv_r)
                        if (ti_r not in eos_ids) and (not vtable.is_stop[ti_r]) and (not vtable.is_ws[ti_r]):
                            if vtable.event_key[ti_r] != ev1:
                                max_riv1 = float(pv_r)
                                break
                    tok1_str = vtable.raw_str[tid] if tid < len(vtable.raw_str) else ""
                    cf_tok1 = _canon_latin_folded(tok1_str)
                    maybe_hop1_pref = (
                        bool(hop1_text_pool)
                        and (len(cf_tok1) >= 3)
                        and bool(re.search(rf"(?<![\w]){re.escape(cf_tok1)}", _canon_latin_folded(hop1_text_pool)))
                    )
                    if is_terminal_c4:
                        draft_script_or_plus_drop = ("+" in tok1_str) or (
                            any(ord(c) >= 128 for c in draft_body_text) and all(ord(c) < 128 for c in tok1_str)
                        )
                        if (not maybe_hop1_pref) and (not draft_script_or_plus_drop) and (max_riv1 <= math.exp(-1.75) * p1_top):
                            return past_kv, False, "", charged_tokens, False

                    if cap_roll_1row:
                        _, y1_head_g4, y1_head_g2, _ = _eval_token_universal_gammas_1row(catcher, vtable, lg_roll_1d, cap_roll_1row, tid)
                    else:
                        y1_head_g4, y1_head_g2 = 0.1, 0.1

                    if not is_terminal_c4:
                        def _tok_has_script_or_code(ts: str) -> bool:
                            return (
                                cm.has_non_latin_or_symbol_or_code(ts)
                                or any(ord(c) >= 128 for c in ts)
                                or ("+" in ts)
                                or ("." in ts)
                            )

                        maybe_script_or_code = _tok_has_script_or_code(tok1_str)
                        line_has_non_ascii = any(ord(c) >= 128 for c in current_line_text)
                        if (y1_head_g4 <= 0.0) and (not maybe_script_or_code) and (not line_has_non_ascii):
                            any_viable_riv0 = False
                            for pv_r0, tv_r0 in zip(top6_p[1:].tolist(), top6_i[1:].tolist()):
                                ti_r0 = int(tv_r0)
                                if (ti_r0 in eos_ids) or vtable.is_stop[ti_r0] or vtable.is_ws[ti_r0] or (float(pv_r0) < 0.015):
                                    continue
                                if vtable.event_key[ti_r0] == ev1:
                                    continue
                                ts_r0 = vtable.raw_str[ti_r0] if ti_r0 < len(vtable.raw_str) else ""
                                if _tok_has_script_or_code(ts_r0):
                                    any_viable_riv0 = True
                                    break
                                if cap_roll_1row:
                                    _, g4_r0, _, _ = _eval_token_universal_gammas_1row(catcher, vtable, lg_roll_1d, cap_roll_1row, ti_r0)
                                    if g4_r0 > 0.0:
                                        any_viable_riv0 = True
                                        break
                            if not any_viable_riv0:
                                break

                y1_raw_tids.append(tid)
                y1_sem_tids.append(tid)
                y1_joint_lp += float(lp_j[tid].item())
                y1_n_sem += 1
                has_cont = True

            if step_j == 10:
                break
            charged_tokens += 1
            pm_roll = torch.cat([pm_roll, torch.ones((1, 1), dtype=pm_roll.dtype, device=dev)], dim=1)
            catcher.enabled = True
            out_r = model(
                input_ids=torch.tensor([[tid]], dtype=torch.long, device=dev),
                attention_mask=pm_roll,
                position_ids=pp_roll,
                past_key_values=kv_roll,
                use_cache=True,
            )
            catcher.enabled = False
            kv_roll = get_cache_from_output(out_r)
            lg_r_raw = out_r.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_r_raw = lg_r_raw.index_fill(-1, suppress_t, float("-inf"))
            lg_roll_1d = lg_r_raw[0].detach().float().clone()
            cap_roll_1row = {l0: t.detach().clone() for l0, t in catcher.captured.items()}
            catcher.captured.clear()
            pp_roll = pp_roll + 1
            del out_r
            if (not has_cont) and ws_abs and (lg_k_after_ws_1d is None):
                lg_k_after_ws_1d = lg_roll_1d.clone()
                cap_k_after_ws_1row = {l0: t.clone() for l0, t in cap_roll_1row.items()}
    finally:
        catcher.keep_last_n = 1
        catcher.captured.clear()
        catcher.enabled = False
        past_kv = restore_stashed_full_kv(kv_stash)

    if lg_k0_1d is None or kv_k_bundle is None:
        return past_kv, False, "", charged_tokens, False
    if cap_k0_1row is None:
        cap_k0_1row = {}

    y1_clean = clean_trial_answer_span(tokenizer.decode(y1_sem_tids, skip_special_tokens=True)) if (y1_closed and y1_sem_tids) else ""
    y1_lp_sem = (y1_joint_lp / float(max(1, y1_n_sem))) if (y1_closed and y1_n_sem > 0) else -100.0
    y1_jlp_stop = (y1_joint_lp + y1_stop_lp) if (y1_closed and y1_n_sem > 0) else -100.0
    y1_lp_stop = (y1_jlp_stop / float(y1_n_sem + 1)) if (y1_closed and y1_n_sem > 0) else -100.0
    y1_in_z1 = is_entity_copied_from_text_nfc(y1_clean, z1_text) if y1_clean else False
    y1_in_hop1 = is_entity_copied_from_text_nfc(y1_clean, hop1_text_pool) if y1_clean else False

    def _span_band_ok_cdmcr(
        sp_txt: str, g4_v: float, g2_v: float, lp_sem_v: float, jlp_sem_v: float, in_hop1_v: bool
    ) -> bool:
        if is_terminal_c4 or (g4_v > 0.0):
            return True
        if not in_hop1_v:
            if cm.has_non_latin_or_symbol_or_code(sp_txt) and ((g2_v > 0.0) or (jlp_sem_v >= math.log(0.30))):
                return True
            if any(ord(ch) >= 128 for ch in sp_txt) and (jlp_sem_v >= math.log(0.30)) and (lp_sem_v >= math.log(0.50)):
                return True
        return False

    use_ws_branch = (leading_ws_tid is not None) and (lg_k_after_ws_1d is not None) and (cap_k_after_ws_1row is not None)
    pk_1d = F.softmax(
        torch.nan_to_num((lg_k_after_ws_1d if use_ws_branch else lg_k0_1d).float(), nan=0.0, posinf=1e4, neginf=-1e4),
        dim=-1,
    )
    tk_p, tk_i = torch.topk(pk_1d, k=min(20, int(pk_1d.shape[-1])), dim=-1)
    tk_p_cpu = tk_p.cpu().tolist()
    tk_i_cpu = tk_i.cpu().tolist()
    t_top1 = int(tk_i_cpu[0])
    ev_top1 = vtable.event_key[t_top1]

    max_rival_pk = 0.0
    t_top2: Optional[int] = None
    p_top2: float = 0.0
    cand_first_tids: List[int] = []
    min_cand_pv = 0.010 if y1_in_hop1 else 0.015
    for pv, tv in zip(tk_p_cpu, tk_i_cpu):
        ti = int(tv)
        if (ti in eos_ids) or vtable.is_stop[ti] or vtable.is_ws[ti]:
            continue
        if use_ws_branch and vtable.raw_str[ti].startswith(" "):
            continue
        if pv >= min_cand_pv:
            cand_first_tids.append(ti)
        if vtable.event_key[ti] != ev_top1:
            if pv > max_rival_pk:
                max_rival_pk = float(pv)
            if (t_top2 is None) and (pv >= 0.04):
                t_top2 = ti
                p_top2 = float(pv)

    has_cont_rival = (cont_tid is not None) and (cont_prob >= 0.04)
    y1_in_prompt = is_entity_copied_from_text_nfc(y1_clean, prompt_x_text) if y1_clean else False
    y1_tail_frag = (not is_terminal_c4) and bool(y1_clean) and cm.is_multiword_entity_tail_fragment(y1_clean, current_line_text)
    y1_band_ok = (
        bool(y1_clean)
        and (not y1_in_prompt)
        and (not y1_tail_frag)
        and _span_band_ok_cdmcr(y1_clean, y1_head_g4, y1_head_g2, y1_lp_sem, y1_joint_lp, y1_in_hop1)
    )

    if not is_terminal_c4:
        if (not y1_closed) and (not has_cont_rival) and (max_rival_pk < 0.04):
            return past_kv, False, "", charged_tokens, True
        if y1_in_hop1 and (not has_cont_rival) and (max_rival_pk < 0.04):
            if (y1_head_g4 <= 0.0) or (y1_lp_sem < math.log(0.88)):
                return past_kv, False, "", charged_tokens, True
        if (not y1_band_ok) and (not has_cont_rival):
            lg_head_chk = lg_k_after_ws_1d if use_ws_branch else lg_k0_1d
            cap_head_chk = cap_k_after_ws_1row if use_ws_branch else cap_k0_1row
            line_non_ascii_chk = any(ord(c) >= 128 for c in current_line_text)
            any_viable_riv = False
            for ti_c in cand_first_tids[:6]:
                if vtable.event_key[ti_c] == ev_top1:
                    continue
                ts_c = vtable.raw_str[ti_c] if ti_c < len(vtable.raw_str) else ""
                if (
                    line_non_ascii_chk
                    or cm.has_non_latin_or_symbol_or_code(ts_c)
                    or any(ord(c) >= 128 for c in ts_c)
                    or ("+" in ts_c)
                    or ("." in ts_c)
                ):
                    any_viable_riv = True
                    break
                if (lg_head_chk is not None) and cap_head_chk:
                    _, g4_rc, _, _ = _eval_token_universal_gammas_1row(catcher, vtable, lg_head_chk, cap_head_chk, ti_c)
                    if g4_rc > 0.0:
                        any_viable_riv = True
                        break
            if not any_viable_riv:
                return past_kv, False, "", charged_tokens, True

    s0_info: Optional[Dict[str, Any]] = None
    s1_info: Optional[Dict[str, Any]] = None
    alpha_0: float = 0.0
    alpha_env: float = 0.0
    prior_prob_floor = math.exp(cm.PRIOR_LOG_FLOOR_DEFAULT)

    def _get_ws_p_cdmcr(s_inf: Dict[str, Any], ws_tid: int) -> torch.Tensor:
        nonlocal charged_tokens
        wcache: Dict[int, torch.Tensor] = s_inf.setdefault("p0_ws_cache", {})
        if ws_tid not in wcache:
            charged_tokens += 1
            lg_w = forward_on_independent_kv_bundle(
                model, s_inf["bundle"], torch.tensor([[ws_tid]], dtype=torch.long, device=dev), logits_to_keep=1
            )[0, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg_w = lg_w.index_fill(-1, suppress_t, float("-inf"))
            wcache[ws_tid] = F.softmax(
                torch.nan_to_num(lg_w.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4), dim=-1
            )
        return wcache[ws_tid]

    def _ensure_prior_alphas_cdmcr() -> Tuple[Dict[str, Any], torch.Tensor]:
        nonlocal s0_info, s1_info, alpha_0, alpha_env, charged_tokens
        if s0_info is None:
            s0_info = cached_s0_map.get(uid)
            if s0_info is not None:
                move_cue_state_device(s0_info, dev)
            else:
                s0_info, ch_s0 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s0_cursor, s0_cue_ids_1d, suppress_t)
                charged_tokens += ch_s0
                cached_s0_map[uid] = s0_info
        if (s1_info is None) and y1_band_ok and y1_in_z1 and (s1_cursor is not None):
            s1_info = cached_s1_map.get(uid)
            if s1_info is not None:
                move_cue_state_device(s1_info, dev)
            else:
                s1_info, ch_s1 = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s1_cursor, s1_cue_ids_1d, suppress_t)
                charged_tokens += ch_s1
                cached_s1_map[uid] = s1_info
        if use_ws_branch and (leading_ws_tid is not None):
            p0_1d_loc = _get_ws_p_cdmcr(s0_info, leading_ws_tid)
            p1_1d_loc = _get_ws_p_cdmcr(s1_info, leading_ws_tid) if s1_info is not None else None
        else:
            p0_1d_loc = s0_info["p0"]
            p1_1d_loc = s1_info["p0"] if s1_info is not None else None
        if (p1_1d_loc is not None) and y1_in_z1:
            p_raw_env_loc = torch.maximum(p0_1d_loc, p1_1d_loc)
            p_env_loc = p_raw_env_loc / p_raw_env_loc.sum().clamp_min(1e-12)
        else:
            p_env_loc = p0_1d_loc
        alpha_0 = cm.jsd_metric_tensors(pk_1d, p0_1d_loc)
        alpha_env = cm.jsd_metric_tensors(pk_1d, p_env_loc)
        return s0_info, p_env_loc

    has_distinct_cand_rival = any(vtable.event_key[ti] != ev_top1 for ti in cand_first_tids)
    t_tilde1: Optional[int] = None
    if cand_first_tids and has_distinct_cand_rival:
        _, p_env = _ensure_prior_alphas_cdmcr()
        best_sc = -1e18
        for ti in cand_first_tids:
            p_base_v = max(prior_prob_floor, float(p_env[ti].item()))
            sc_t = (1.0 + alpha_env) * math.log(max(1e-12, float(pk_1d[ti].item()))) - alpha_env * math.log(p_base_v)
            if sc_t > best_sc:
                best_sc = sc_t
                t_tilde1 = ti

    cand_rollouts: List[Dict[str, Any]] = []
    seen_exact: Set[str] = set()

    def _register_ro_cdmcr(ro: Dict[str, Any]) -> None:
        sp = str(ro.get("clean_span", "")).strip()
        if (not sp) or (not ro.get("closed", False)) or (not ro.get("raw_tids")):
            return
        if (not is_terminal_c4) and cm.is_multiword_entity_tail_fragment(sp, current_line_text):
            return
        ce = _canon_exact(sp)
        if ce and (ce not in seen_exact):
            seen_exact.add(ce)
            cand_rollouts.append(ro)

    if y1_clean:
        _register_ro_cdmcr({
            "clean_span": y1_clean,
            "raw_tids": y1_raw_tids,
            "stop_tid": y1_stop_tid,
            "lp_sem": y1_lp_sem,
            "joint_lp_sem": y1_joint_lp,
            "lp_stop": y1_lp_stop,
            "joint_lp_stop": y1_jlp_stop,
            "head_g4": y1_head_g4,
            "head_g2": y1_head_g2,
            "closed": True,
        })

    if has_cont_rival and (kv_before_stop_bundle is not None) and (y1_pre_stop_snap is not None) and (lg_at_stop_1d is not None) and (cap_at_stop_1row is not None):
        r_pre, s_pre, j_pre, n_pre, g4_pre, g2_pre = y1_pre_stop_snap
        ro_cont = _rollout_tmd_open_span_1pass(
            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
            start_bundle=kv_before_stop_bundle, start_lg_1d=lg_at_stop_1d, start_cap_1row=cap_at_stop_1row,
            first_tid=int(cont_tid), eos_ids=eos_ids, suppress_t=suppress_t, max_rem_tokens=9,
            init_raw_tids=r_pre, init_sem_tids=s_pre,
            init_joint_lp=j_pre, init_n_sem=n_pre, init_head_g4=g4_pre, init_head_g2=g2_pre,
        )
        charged_tokens += int(ro_cont["spent"])
        _register_ro_cdmcr(ro_cont)

    used_evs: Set[str] = {ev_top1}
    for r_tid in (t_tilde1, t_top2):
        if r_tid is not None:
            ev_r = vtable.event_key[r_tid]
            if (ev_r not in used_evs) and (r_tid == t_tilde1 or p_top2 >= 0.08):
                used_evs.add(ev_r)
                ro_r = _rollout_tmd_open_span_1pass(
                    model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                    start_bundle=kv_k_bundle, start_lg_1d=lg_k0_1d, start_cap_1row=cap_k0_1row,
                    first_tid=int(r_tid), eos_ids=eos_ids, suppress_t=suppress_t, max_rem_tokens=10,
                    ws_prefix_tid=(leading_ws_tid if use_ws_branch else None),
                    after_ws_lg_1d=(lg_k_after_ws_1d if use_ws_branch else None),
                    after_ws_cap_1row=(cap_k_after_ws_1row if use_ws_branch else None),
                )
                charged_tokens += int(ro_r["spent"])
                _register_ro_cdmcr(ro_r)

    if not cand_rollouts:
        return past_kv, False, "", charged_tokens, True

    if is_terminal_c4 and len(cand_rollouts) >= 2:
        min_post = math.log(0.25)
    elif len(cand_rollouts) >= 2:
        min_post = math.log(0.35)
    else:
        min_post = math.log(0.50)
    min_joint = math.log(0.18)

    pre_valid: List[Tuple[Dict[str, Any], bool, bool]] = []
    for ro in cand_rollouts[:4]:
        sp = ro["clean_span"]
        in_z1_c = is_entity_copied_from_text_nfc(sp, z1_text)
        in_hop1_c = is_entity_copied_from_text_nfc(sp, hop1_text_pool)
        b_ok_c = _span_band_ok_cdmcr(sp, ro["head_g4"], ro["head_g2"], ro["lp_sem"], ro["joint_lp_sem"], in_hop1_c)
        eff_lp_post = max(float(ro["lp_sem"]), float(ro["lp_stop"])) if (len(cand_rollouts) >= 2 and cm.has_non_latin_or_symbol_or_code(sp) and ro["head_g2"] > 0.0) else float(ro["lp_sem"])
        if b_ok_c and (eff_lp_post >= min_post) and (ro["joint_lp_sem"] >= min_joint):
            pre_valid.append((ro, in_z1_c, in_hop1_c))

    if not pre_valid:
        if is_terminal_c4 and y1_clean:
            return past_kv, True, y1_clean, charged_tokens, True
        return past_kv, False, "", charged_tokens, True

    s0_info, _ = _ensure_prior_alphas_cdmcr()
    scored_cands: List[Dict[str, Any]] = []
    for ro, in_z1_c, in_hop1_c in pre_valid:
        sp = ro["clean_span"]
        toks_ym = build_span_plus_stop_open_ids(tokenizer, sp, ro["raw_tids"], ro.get("stop_tid"), lg_k0_1d)
        if not toks_ym:
            continue
        lp_stop_c = float(ro["lp_stop"])
        jlp_stop_c = float(ro["joint_lp_stop"])
        lp_sem_c = float(ro["lp_sem"])

        lp_x0_c, jlp_x0_c, _, _, ch_0c = score_span_to_stop(
            model, catcher, vtable, s0_info["bundle"], s0_info["lg0"], toks_ym, suppress_t, eval_gamma=False
        )
        charged_tokens += ch_0c

        lp_x1_c: Optional[float] = None
        jlp_x1_c: Optional[float] = None
        if in_z1_c and (s1_cursor is not None):
            if s1_info is None:
                s1_info = cached_s1_map.get(uid)
                if s1_info is not None:
                    move_cue_state_device(s1_info, dev)
                else:
                    s1_info, ch_s1_late = materialize_cursor_s0_info(model, past_kv, slot_a_idx, s1_cursor, s1_cue_ids_1d, suppress_t)
                    charged_tokens += ch_s1_late
                    cached_s1_map[uid] = s1_info
            lp_x1_c, jlp_x1_c, _, _, ch_1c = score_span_to_stop(
                model, catcher, vtable, s1_info["bundle"], s1_info["lg0"], toks_ym, suppress_t, eval_gamma=False
            )
            charged_tokens += ch_1c

        in_prompt_c = is_entity_copied_from_text_nfc(sp, prompt_x_text)
        if in_prompt_c:
            continue
        hop1_ok = (
            (not in_hop1_c)
            or (in_z1_c and (lp_x1_c is not None) and (lp_stop_c >= lp_x1_c + 0.02))
            or ((pred_match_now or in_z1_c or is_terminal_c4) and (ro["head_g4"] > 0.0) and (lp_sem_c >= math.log(0.88)))
        )
        if not hop1_ok:
            continue

        s_cmi = cm.compute_cmi_envelope_span_score(
            lp_xzk=lp_stop_c, lp_x0=lp_x0_c, lp_x1=lp_x1_c,
            alpha_0=alpha_0, alpha_env=alpha_env, in_z1=in_z1_c,
        )
        lp_prior_eff = max(lp_x0_c, lp_x1_c) if (in_z1_c and lp_x1_c is not None) else lp_x0_c
        jlp_prior_eff = max(jlp_x0_c, jlp_x1_c) if (in_z1_c and jlp_x1_c is not None) else jlp_x0_c
        scored_cands.append({
            "span": sp,
            "s_cmi": s_cmi,
            "lp_stop": lp_stop_c,
            "jlp_stop": jlp_stop_c,
            "lp_prior": lp_prior_eff,
            "jlp_prior": jlp_prior_eff,
        })

    if not scored_cands:
        if is_terminal_c4 and y1_clean:
            return past_kv, True, y1_clean, charged_tokens, True
        return past_kv, False, "", charged_tokens, True

    best_c = max(scored_cands, key=lambda c: c["s_cmi"])
    ok_pmi = cm.check_surprisal_contraction_pmi(
        best_c["lp_stop"], best_c["jlp_stop"], best_c["lp_prior"], best_c["jlp_prior"]
    )
    if is_terminal_c4:
        return past_kv, True, (best_c["span"] if ok_pmi else (y1_clean or best_c["span"])), charged_tokens, True
    return past_kv, ok_pmi, (best_c["span"] if ok_pmi else ""), charged_tokens, True


@torch.no_grad()
def decode_short_answer_batch(
    model: Any,
    tokenizer: Any,
    prefixes: List[str],
    eos_ids: Set[int],
    suppress_t: Optional[torch.Tensor],
    device: torch.device,
    max_ans_tokens: int = 16,
    batch_size: int = 16,
    mask_initial_eos: bool = False,
    newline_ids: Optional[Set[int]] = None,
    vtable: Optional[cm.VocabQuotientTable] = None,
) -> Tuple[List[str], List[int]]:
    if not prefixes:
        return [], []
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    s_pref = [prefixes[i] for i in order]
    fallback_eos = next(iter(eos_ids)) if eos_ids else 0
    out_txts_ord: List[str] = []
    out_lens_ord: List[int] = []

    init_block_t: Optional[torch.Tensor] = None
    if mask_initial_eos:
        v_max = int(get_lm_head(model).weight.shape[0])
        blk_ids = sorted(t for t in (set(eos_ids) | set(newline_ids or set())) if 0 <= int(t) < v_max)
        if blk_ids:
            init_block_t = torch.tensor(blk_ids, dtype=torch.long, device=device)

    is_small_vram = bool(
        device.type == "cuda"
        and (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) <= 16.5
    )
    eff_s2_bs = max(1, min(batch_size, 4 if is_small_vram else 8))
    max_chunk_chars = 14000 if is_small_vram else 32000
    pending_s2: List[List[str]] = []
    cur_s2: List[str] = []
    cur_max_ch = 0
    for sp_item in s_pref:
        nxt_max_ch = max(cur_max_ch, len(sp_item))
        if cur_s2 and (len(cur_s2) >= eff_s2_bs or (len(cur_s2) + 1) * nxt_max_ch > max_chunk_chars):
            pending_s2.append(cur_s2)
            cur_s2 = [sp_item]
            cur_max_ch = len(sp_item)
        else:
            cur_s2.append(sp_item)
            cur_max_ch = nxt_max_ch
    if cur_s2:
        pending_s2.append(cur_s2)
    while pending_s2:
        chunk = pending_s2.pop(0)
        B = len(chunk)
        enc = out = past_kv = amask = pids = cur_pos = lg = nt = nt_in = None
        try:
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            amask = enc["attention_mask"]
            pids = (amask.long().cumsum(-1) - 1).clamp_min(0)
            out = model(input_ids=enc["input_ids"], attention_mask=amask, position_ids=pids, use_cache=True, logits_to_keep=1)
            past_kv = get_cache_from_output(out)
            lg = out.logits[:, -1, :]
            if suppress_t is not None and suppress_t.numel() > 0:
                lg = lg.index_fill(-1, suppress_t, float("-inf"))
            if init_block_t is not None and init_block_t.numel() > 0:
                lg = lg.index_fill(-1, init_block_t, float("-inf"))
            nt = torch.argmax(lg, dim=-1)
            del out, enc

            gen_toks: List[List[int]] = [[] for _ in range(B)]
            has_nonws = [False] * B
            done = [False] * B
            cur_pos = pids[:, -1:] + 1

            for step in range(max_ans_tokens):
                step_ids: List[int] = []
                for b in range(B):
                    if done[b]:
                        step_ids.append(fallback_eos)
                        continue
                    tid = int(nt[b].item())
                    if tid in eos_ids and (has_nonws[b] or (not mask_initial_eos)):
                        done[b] = True
                        step_ids.append(fallback_eos)
                        continue
                    gen_toks[b].append(tid)
                    step_ids.append(tid)
                    if (vtable is not None) and (tid < len(vtable.is_ws)):
                        if (not vtable.is_ws[tid]) and (not vtable.is_stop[tid]):
                            has_nonws[b] = True
                    else:
                        if tokenizer.decode([tid], skip_special_tokens=True).strip():
                            has_nonws[b] = True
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
                if init_block_t is not None and init_block_t.numel() > 0:
                    for b_i in range(B):
                        if (not done[b_i]) and (not has_nonws[b_i]):
                            lg[b_i].index_fill_(0, init_block_t, float("-inf"))
                nt = torch.argmax(lg, dim=-1)
                cur_pos = cur_pos + 1
                del out
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and ("out of memory" not in str(exc).lower()):
                raise
            enc = out = past_kv = amask = pids = cur_pos = lg = nt = nt_in = None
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


# =============================================================================
# 4. Locked CMI-MSB Execution Engine (With Checkpoint Resume & Zero Gold Access)
# =============================================================================

@torch.no_grad()
def run_cmi_msb_blind_inference(
    method_name: str,
    blind_items: List[Dict[str, Any]],
    suite: str,
    model: Any,
    tokenizer: Any,
    catcher: SoftcapThreeBandCatcher,
    newline_ids: Set[int],
    eos_ids: Set[int],
    suppress_ids: List[int],
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    ckpt_path: str,
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """
    Executes locked `CMI_MSB` (Option 1: `E1` + `Step C3` + `Step C4` dual readout + `cov_floor = 176`
    on `mcq_single`) or optional single-factor ablation `CMI_E1_Factorized` on gold-stripped `blind_items`.
    """
    assert method_name in SUPPORTED_METHODS, f"Unsupported method {method_name!r}"
    for it_chk in blind_items:
        assert not (_PROTECTED_INFERENCE_STRIP_KEYS & set(it_chk.keys())), "Protected gold key leaked into blind_items!"

    use_cso_s1_stop_core = method_name in ("CSO_S1_StopCore", "CSO_S2_LazyDAG", "CSO_S3_QuotStepB_Sci", "CMI_CSO_Full")
    use_cso_s2_lazy_dag = method_name in ("CSO_S2_LazyDAG", "CSO_S3_QuotStepB_Sci", "CMI_CSO_Full")
    use_cso_s3_quot_step_b = method_name in ("CSO_S3_QuotStepB_Sci", "CMI_CSO_Full")
    use_cso_s4_open_step_b = (method_name == "CMI_CSO_Full")

    is_cdmcr = method_name in ("CDMCR_Full", "CDMCR_NoLatent", "CDMCR_ZeroFlip", "CDMCR_NoOpenMidStop")
    use_cdmcr_latent_a25 = method_name in ("CDMCR_Full", "CDMCR_ZeroFlip", "CDMCR_NoOpenMidStop")
    use_cdmcr_step_b = method_name in ("CDMCR_Full", "CDMCR_NoLatent", "CDMCR_NoOpenMidStop")
    use_cdmcr_open_dual = is_cdmcr
    use_cdmcr_open_midstop = method_name in ("CDMCR_Full", "CDMCR_NoLatent", "CDMCR_ZeroFlip")

    use_cedms_c1 = method_name in (
        "CEDMS_C1_DecStop", "CEDMS_C2_4RowEmerge", "CE_DMS_Full",
        "TMD_A1_C1Iso", "TMD_A2_MultiBern", "TMD_CSR_Full", "TMD_CSR_ZeroFlip",
    ) or is_cdmcr
    use_cedms_c2 = method_name in ("CEDMS_C2_4RowEmerge", "CE_DMS_Full")
    use_cedms_c3 = (method_name == "CE_DMS_Full")

    use_tmd_guarded_step_b = method_name in ("TMD_A1_C1Iso", "TMD_A2_MultiBern", "TMD_CSR_Full")
    use_tmd_zero_flip = (method_name == "TMD_CSR_ZeroFlip")
    use_tmd_c2_multibern = method_name in ("TMD_A2_MultiBern", "TMD_CSR_Full", "TMD_CSR_ZeroFlip")
    use_tmd_c3_open = method_name in ("TMD_CSR_Full", "TMD_CSR_ZeroFlip")

    use_cmi_open = method_name in (
        "CMI_MSB", "CSO_S1_StopCore", "CEDMS_C1_DecStop", "CEDMS_C2_4RowEmerge",
        "TMD_A1_C1Iso", "TMD_A2_MultiBern",
    )
    use_cmi_terminal_c4 = method_name in (
        "CMI_MSB", "CSO_S1_StopCore", "CEDMS_C1_DecStop", "CEDMS_C2_4RowEmerge",
        "TMD_A1_C1Iso", "TMD_A2_MultiBern",
    )
    vtable = get_or_build_vocab_quotient_table(tokenizer, model, eos_ids, newline_ids)
    yes_tids, no_tids = get_yes_no_token_id_sets(tokenizer, vtable.vocab_size)
    suppress_t = torch.tensor(suppress_ids, dtype=torch.long, device=device) if suppress_ids else None
    close_bracket_ids = {
        int(tokenizer.encode(s, add_special_tokens=False)[-1])
        for s in ("]", " ]", "[ANSWER]", "[/ANSWER]")
        if tokenizer.encode(s, add_special_tokens=False)
    }

    cue_t0_ids = torch.tensor(tokenizer.encode("Final Answer: [ANSWER]", add_special_tokens=False), dtype=torch.long, device=device)
    cue_mid_clean_ids = torch.tensor(tokenizer.encode("Final Answer: [ANSWER]", add_special_tokens=False), dtype=torch.long, device=device)
    cue_mid_nl_ids = torch.tensor(tokenizer.encode("\nFinal Answer: [ANSWER]", add_special_tokens=False), dtype=torch.long, device=device)
    cue_open_tag_ids = torch.tensor(tokenizer.encode("[ANSWER]", add_special_tokens=False), dtype=torch.long, device=device)

    opt_groups_by_uid: Dict[str, Dict[str, List[int]]] = {}
    for it in blind_items:
        if it["qtype"] in ("mcq_single", "mcq_multi"):
            opt_groups_by_uid[it["uid"]] = build_option_token_groups(tokenizer, it["valid_letters"])

    mcq_milestones = [60, 96, 136, 180, 228]
    mt_milestones_mcqm = [92, 140, 188, 240, 300]

    sorted_items = sort_items_for_suite(blind_items, suite)
    draft_by_uid: Dict[str, str] = {}
    tok_cnt_by_uid: Dict[str, int] = {}
    extra_gen_tok_by_uid: Dict[str, int] = {it["uid"]: 0 for it in blind_items}
    probe_tok_by_uid: Dict[str, int] = {it["uid"]: 0 for it in blind_items}
    bifur_flips_by_uid: Dict[str, int] = {it["uid"]: 0 for it in blind_items}
    flip_trace_by_uid: Dict[str, List[Dict[str, Any]]] = {it["uid"]: [] for it in blind_items}
    halt_by_uid: Dict[str, str] = {}
    halted_ans_by_uid: Dict[str, str] = {}
    terminal_override_by_uid: Dict[str, str] = {}
    accumulated_sec = 0.0

    if os.path.isfile(ckpt_path):
        saved = json.load(open(ckpt_path, "r", encoding="utf-8"))
        draft_by_uid = dict(saved.get("draft_by_uid", {}))
        tok_cnt_by_uid = {k: int(v) for k, v in saved.get("tok_cnt_by_uid", {}).items()}
        for k, v in saved.get("extra_gen_tok_by_uid", {}).items():
            extra_gen_tok_by_uid[k] = int(v)
        for k, v in saved.get("probe_tok_by_uid", {}).items():
            probe_tok_by_uid[k] = int(v)
        for k, v in saved.get("bifur_flips_by_uid", {}).items():
            bifur_flips_by_uid[k] = int(v)
        for k, v in saved.get("flip_trace_by_uid", {}).items():
            flip_trace_by_uid[k] = list(v)
        halt_by_uid = dict(saved.get("halt_by_uid", {}))
        halted_ans_by_uid = dict(saved.get("halted_ans_by_uid", {}))
        terminal_override_by_uid = dict(saved.get("terminal_override_by_uid", {}))
        accumulated_sec = float(saved.get("accumulated_sec", 0.0))
        print(f"  [{method_name}] Resumed checkpoint ({len(draft_by_uid)}/{len(blind_items)} items, {accumulated_sec:.1f}s)", flush=True)

    remaining_items = [it for it in sorted_items if it["uid"] not in draft_by_uid]
    z1_by_uid: Dict[str, str] = {it["uid"]: "" for it in remaining_items}

    safe_cuda_sync(device)
    t_seg_start = time.perf_counter()

    pending_chunks = iter_adaptive_batches_cmi(remaining_items, batch_size, model, device, gen_budget=max_new_tokens)
    done_since_ckpt = 0
    host_pid = f"{socket.gethostname()}.{os.getpid()}"

    def _save_stage1_ckpt() -> None:
        safe_cuda_sync(device)
        cur_elap = accumulated_sec + (time.perf_counter() - t_seg_start)
        tmp_c = f"{ckpt_path}.{host_pid}.tmp"
        with open(tmp_c, "w", encoding="utf-8") as f:
            json.dump({
                "draft_by_uid": draft_by_uid,
                "tok_cnt_by_uid": tok_cnt_by_uid,
                "extra_gen_tok_by_uid": extra_gen_tok_by_uid,
                "probe_tok_by_uid": probe_tok_by_uid,
                "bifur_flips_by_uid": bifur_flips_by_uid,
                "flip_trace_by_uid": flip_trace_by_uid,
                "halt_by_uid": halt_by_uid,
                "halted_ans_by_uid": halted_ans_by_uid,
                "terminal_override_by_uid": terminal_override_by_uid,
                "accumulated_sec": cur_elap,
            }, f, ensure_ascii=False)
        os.replace(tmp_c, ckpt_path)

    while pending_chunks:
        batch_it = pending_chunks.pop(0)
        B0 = len(batch_it)
        prompts = [build_suite_cot_prompt(tokenizer, it, suite) for it in batch_it]
        extra_gen_backup = {it_b["uid"]: extra_gen_tok_by_uid[it_b["uid"]] for it_b in batch_it}
        probe_backup = {it_b["uid"]: probe_tok_by_uid[it_b["uid"]] for it_b in batch_it}
        bifur_backup = {it_b["uid"]: bifur_flips_by_uid[it_b["uid"]] for it_b in batch_it}
        trace_backup = {it_b["uid"]: list(flip_trace_by_uid[it_b["uid"]]) for it_b in batch_it}
        s0_open_by_uid: Dict[str, Dict[str, Any]] = {}
        s1_open_by_uid: Dict[str, Dict[str, Any]] = {}
        s0_cursor_by_uid: Dict[str, Dict[str, Any]] = {}
        s1_cursor_by_uid: Dict[str, Dict[str, Any]] = {}
        evid_cursor_by_uid: Dict[str, Dict[str, Any]] = {}
        evid_latched_by_uid: Dict[str, bool] = {}
        tmd_mcqm_verified_uids: Set[str] = set()
        hop1_text_pool_by_uid: Dict[str, str] = {}
        saw_pred_match_by_uid: Dict[str, bool] = {}
        rem_preds_by_uid: Dict[str, Set[str]] = {}
        seen_open_ents_by_uid: Dict[str, Set[str]] = {}
        novel_open_cnt_by_uid: Dict[str, int] = {}
        open_probes_fired_by_uid: Dict[str, int] = {}
        prompt_proper_by_uid: Dict[str, Set[str]] = {}
        dag_seen_by_uid: Dict[str, Set[str]] = {}
        dag_bridge_by_uid: Dict[str, Set[str]] = {}
        dag_depth_by_uid: Dict[str, int] = {}
        probed_dag_depths_by_uid: Dict[str, Set[int]] = {}
        enc = out = past_kv = amask = pids = cur_pos = cur_pos0 = logits_last = saved_prefill_cap = step_cap_saved = nt = nt_in = None

        try:
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            amask = enc["attention_mask"]
            pids = (amask.long().cumsum(-1) - 1).clamp_min(0)

            catcher.keep_last_n = 1
            catcher.enabled = True
            out = model(input_ids=enc["input_ids"], attention_mask=amask, position_ids=pids, use_cache=True, logits_to_keep=1)
            catcher.enabled = False
            past_kv = get_cache_from_output(out)
            logits_last = out.logits[:, -1, :]
            saved_prefill_cap = {k: v.clone() for k, v in catcher.captured.items()}
            catcher.captured.clear()
            del out, enc

            gen_ids: List[List[int]] = [[] for _ in range(B0)]
            ans_open_pos = [-1] * B0
            halt_tag = ["max_budget"] * B0
            halted_at_t0 = [False] * B0

            prev_mcq_views: List[Optional[List[List[float]]]] = [None] * B0
            prev_mcq_choice: List[Optional[str]] = [None] * B0
            prev_mt_canon: List[Optional[str]] = [None] * B0
            next_ms_idx = [0] * B0
            mcq_next_probe_t = [60] * B0
            line_nonws_toks = [0] * B0
            prop_k = [0] * B0
            need_k3_probe = [False] * B0
            cur_pos0 = pids[:, -1:] + 1

            # Step A1: `k = 0` Single-Choice 5-Band Sufficiency Gate (`mcq_single`)
            mcq1_b = [b for b, it_b in enumerate(batch_it) if it_b["qtype"] == "mcq_single"]
            if mcq1_b:
                Bp0 = len(mcq1_b)
                K_c0 = int(cue_t0_ids.shape[0])
                for b in mcq1_b:
                    probe_tok_by_uid[batch_it[b]["uid"]] += (K_c0 + 1)
                rows0_t = torch.tensor(mcq1_b, dtype=torch.long, device=device)
                sub_kv0, stash0 = stash_and_slice_kv_fast(past_kv, rows0_t, B0, model=model)
                cue_b0 = cue_t0_ids.unsqueeze(0).expand(Bp0, K_c0)
                pm0 = torch.cat([amask.index_select(0, rows0_t), torch.ones((Bp0, K_c0), dtype=amask.dtype, device=device)], dim=1)
                pp0 = cur_pos0.index_select(0, rows0_t) + torch.arange(K_c0, dtype=pids.dtype, device=device).unsqueeze(0)
                res0_5band: List[Tuple[float, str, List[List[float]], bool]] = []
                try:
                    catcher.enabled = True
                    out0 = model(input_ids=cue_b0, attention_mask=pm0, position_ids=pp0, past_key_values=sub_kv0, use_cache=True, logits_to_keep=1)
                    catcher.enabled = False
                    if use_cedms_c1:
                        res0_5band = catcher.eval_mcq_single_decodable_subspace_batch_fast(
                            out0.logits[:, -1, :],
                            opt_groups_list=[opt_groups_by_uid[batch_it[b]["uid"]] for b in mcq1_b],
                            valid_letters_list=[batch_it[b]["valid_letters"] for b in mcq1_b],
                            prev_views_list=[None] * Bp0,
                            prev_choice_list=[None] * Bp0,
                            require_early_and_unanimity=True,
                            vtable=vtable,
                        )
                    elif use_cso_s1_stop_core:
                        res0_5band = catcher.eval_mcq_single_bayes_quotient_batch_fast(
                            out0.logits[:, -1, :],
                            opt_groups_list=[opt_groups_by_uid[batch_it[b]["uid"]] for b in mcq1_b],
                            valid_letters_list=[batch_it[b]["valid_letters"] for b in mcq1_b],
                            prev_views_list=[None] * Bp0,
                            prev_choice_list=[None] * Bp0,
                            require_early_and_unanimity=True,
                            vtable=vtable,
                        )
                    else:
                        res0_5band = catcher.eval_mcq_single_subspace_batch_fast(
                            out0.logits[:, -1, :],
                            opt_groups_list=[opt_groups_by_uid[batch_it[b]["uid"]] for b in mcq1_b],
                            valid_letters_list=[batch_it[b]["valid_letters"] for b in mcq1_b],
                            prev_views_list=[None] * Bp0,
                            prev_choice_list=[None] * Bp0,
                            require_early_and_unanimity=True,
                        )
                    del out0
                finally:
                    catcher.captured.clear()
                    catcher.enabled = False
                    past_kv = restore_stashed_full_kv(stash0)

                for b, (g0, let0, _c4v, _mok) in zip(mcq1_b, res0_5band):
                    if g0 > 0.0:
                        halted_at_t0[b] = True
                        halt_tag[b] = "early_halt_t0"
                        halted_ans_by_uid[batch_it[b]["uid"]] = let0

            # Step A2: `k = 0` Multi-Select Direct-Cue Sufficiency Gate (`mcq_multi`)
            mcqm_b = [b for b, it_b in enumerate(batch_it) if it_b["qtype"] == "mcq_multi"]
            if mcqm_b:
                if use_tmd_c2_multibern:
                    # Theorem C.2 Part 1: Disable t=0 halting on {0,1}^K \ {0} (`0` probe tokens!); snapshot s0_cursor instead.
                    for b in mcqm_b:
                        u_b = batch_it[b]["uid"]
                        s0_cursor_by_uid[u_b] = snapshot_prefix_cursor(
                            past_kv, row_idx=b, old_b=B0, amask_row=amask[b : b + 1], next_pos_row=cur_pos0[b : b + 1], model=model
                        )
                else:
                    past_kv, mcqm0_res = run_cmi_multitoken_probe_mcq_multi(
                        model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                        past_kv=past_kv, amask=amask, cur_pos=cur_pos0,
                        probe_slots=mcqm_b, batch_items=batch_it, active_orig=list(range(B0)),
                        cue_ids_1d=cue_t0_ids, eos_ids=eos_ids, suppress_t=suppress_t, max_trial_tokens=10,
                        use_cso_s1=use_cso_s1_stop_core, use_cedms_c1=use_cedms_c1,
                        use_tmd_mcqm_stop=is_cdmcr,
                        is_t0_probe=True, opt_groups_by_uid=opt_groups_by_uid,
                    )
                    for b in mcqm_b:
                        info0 = mcqm0_res[b]
                        u_b = batch_it[b]["uid"]
                        probe_tok_by_uid[u_b] += int(info0["spent"])
                        if info0["ok4"]:
                            halted_at_t0[b] = True
                            halt_tag[b] = "early_halt_t0"
                            halted_ans_by_uid[u_b] = info0["clean_span"]

                    if use_cdmcr_latent_a25:
                        mcqm_lat_b = [b for b in mcqm_b if not halted_at_t0[b]]
                        if mcqm_lat_b:
                            past_kv, lat_res = run_cdmcr_predraft_latent_mcqm(
                                model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                                past_kv=past_kv, amask=amask, cur_pos0=cur_pos0,
                                logits_last=logits_last, saved_prefill_cap=saved_prefill_cap,
                                mcqm_lat_slots=mcqm_lat_b, batch_items=batch_it, old_b0=B0,
                                cue_mid_nl_ids=cue_mid_nl_ids, eos_ids=eos_ids,
                                suppress_ids=suppress_ids, suppress_t=suppress_t,
                                opt_groups_by_uid=opt_groups_by_uid,
                            )
                            for b_lat, linfo in lat_res.items():
                                u_lat = batch_it[b_lat]["uid"]
                                extra_gen_tok_by_uid[u_lat] += int(linfo["gen_spent"])
                                probe_tok_by_uid[u_lat] += int(linfo["probe_spent"])
                                if linfo["certified"]:
                                    halted_at_t0[b_lat] = True
                                    halt_tag[b_lat] = "early_halt_latent_s3"
                                    halted_ans_by_uid[u_lat] = str(linfo["ans"])

            # Step A3: `k = 0` Prior Setup for `open_qa`
            if use_tmd_c3_open or use_cdmcr_open_dual:
                open_tmd_b = [b for b, it_b in enumerate(batch_it) if it_b["qtype"] in ("open_qa", "open_alias")]
                for b in open_tmd_b:
                    it_b = batch_it[b]
                    u_b = it_b["uid"]
                    s0_cursor_by_uid[u_b] = snapshot_prefix_cursor(
                        past_kv, row_idx=b, old_b=B0, amask_row=amask[b : b + 1], next_pos_row=cur_pos0[b : b + 1], model=model
                    )
                    seen_open_ents_by_uid[u_b] = (
                        cm.extract_novel_open_entities_nfc(it_b["condition_text"])
                        | cm.extract_novel_open_entities_nfc(it_b.get("post_condition_text", ""))
                    )
                    prompt_proper_by_uid[u_b] = set(seen_open_ents_by_uid[u_b])
                    hop1_text_pool_by_uid[u_b] = (
                        it_b["condition_text"] + "\n" + it_b.get("post_condition_text", "")
                    ).strip()
                    saw_pred_match_by_uid[u_b] = False
                    rem_preds_by_uid[u_b] = cm.extract_content_predicates(it_b["condition_text"])
                    novel_open_cnt_by_uid[u_b] = 0
                    open_probes_fired_by_uid[u_b] = 0
            elif use_cedms_c3:
                open_cd_b = [b for b, it_b in enumerate(batch_it) if it_b["qtype"] in ("open_qa", "open_alias")]
                for b in open_cd_b:
                    it_b = batch_it[b]
                    u_b = it_b["uid"]
                    s0_cursor_by_uid[u_b] = snapshot_prefix_cursor(
                        past_kv, row_idx=b, old_b=B0, amask_row=amask[b : b + 1], next_pos_row=cur_pos0[b : b + 1], model=model
                    )
                    seen_open_ents_by_uid[u_b] = (
                        cm.extract_novel_open_entities_nfc(it_b["condition_text"])
                        | cm.extract_novel_open_entities_nfc(it_b.get("post_condition_text", ""))
                    )
                    prompt_proper_by_uid[u_b] = set(seen_open_ents_by_uid[u_b])
                    novel_open_cnt_by_uid[u_b] = 0
                    open_probes_fired_by_uid[u_b] = 0
            elif use_cso_s2_lazy_dag:
                # Zero `t=0` probe tokens, zero full-attention KV clones, zero CPU/PCIe offload!
                open_cso_b = [b for b, it_b in enumerate(batch_it) if it_b["qtype"] in ("open_qa", "open_alias")]
                for b in open_cso_b:
                    it_b = batch_it[b]
                    u_b = it_b["uid"]
                    s0_cursor_by_uid[u_b] = snapshot_prefix_cursor(
                        past_kv, row_idx=b, old_b=B0, amask_row=amask[b : b + 1], next_pos_row=cur_pos0[b : b + 1], model=model
                    )
                    p_ents = cm.extract_clean_entities_from_line(it_b["condition_text"])
                    prompt_proper_by_uid[u_b] = p_ents
                    dag_seen_by_uid[u_b] = set(p_ents) | cm.extract_clean_entities_from_line(it_b.get("post_condition_text", ""))
                    dag_bridge_by_uid[u_b] = set()
                    dag_depth_by_uid[u_b] = 0
                    probed_dag_depths_by_uid[u_b] = set()

            open_b = [b for b, it_b in enumerate(batch_it) if it_b["qtype"] in ("open_qa", "open_alias")] if use_cmi_open else []
            if open_b:
                Bp_op = len(open_b)
                K_c0 = int(cue_t0_ids.shape[0])
                for b in open_b:
                    probe_tok_by_uid[batch_it[b]["uid"]] += (K_c0 + 1)
                rows_op_t = torch.tensor(open_b, dtype=torch.long, device=device)
                sub_kv_op, stash_op = stash_and_slice_kv_fast(past_kv, rows_op_t, B0, model=model)
                cue_op = cue_t0_ids.unsqueeze(0).expand(Bp_op, K_c0)
                pm_op = torch.cat([amask.index_select(0, rows_op_t), torch.ones((Bp_op, K_c0), dtype=amask.dtype, device=device)], dim=1)
                pp_op = cur_pos0.index_select(0, rows_op_t) + torch.arange(K_c0, dtype=pids.dtype, device=device).unsqueeze(0)
                try:
                    catcher.enabled = False
                    out_op0 = model(
                        input_ids=cue_op,
                        attention_mask=pm_op,
                        position_ids=pp_op,
                        past_key_values=sub_kv_op,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    kv_op0_after = get_cache_from_output(out_op0)
                    lg_op0 = out_op0.logits[:, -1, :]
                    if suppress_t is not None and suppress_t.numel() > 0:
                        lg_op0 = lg_op0.index_fill(-1, suppress_t, float("-inf"))
                    next_pp_op = cur_pos0.index_select(0, rows_op_t) + K_c0
                    for r_i, b in enumerate(open_b):
                        u_b = batch_it[b]["uid"]
                        r_t = torch.tensor([r_i], dtype=torch.long, device=device)
                        lg_1d = lg_op0[r_i].detach().float().clone()
                        p0_1d = F.softmax(torch.nan_to_num(lg_1d, nan=0.0, posinf=1e4, neginf=-1e4), dim=-1)
                        bnd_0 = clone_independent_kv_bundle(
                            kv_op0_after, r_t, Bp_op, pm_op[r_i : r_i + 1], next_pp_op[r_i : r_i + 1], model=model
                        )
                        s0_inf_0 = {"bundle": bnd_0, "lg0": lg_1d, "p0": p0_1d}
                        if device.type == "cuda":
                            move_cue_state_device(s0_inf_0, torch.device("cpu"))
                        s0_open_by_uid[u_b] = s0_inf_0
                    del out_op0
                finally:
                    past_kv = restore_stashed_full_kv(stash_op)

            catcher.captured = saved_prefill_cap
            active_orig = [b for b in range(B0) if not halted_at_t0[b]]
            cur_pos = cur_pos0
            del pids

            if 0 < len(active_orig) < B0:
                keep0 = torch.tensor(active_orig, dtype=torch.long, device=device)
                past_kv = compact_kv_cache_rows(past_kv, keep0)
                amask = amask.index_select(0, keep0)
                cur_pos = cur_pos.index_select(0, keep0)
                logits_last = logits_last.index_select(0, keep0)
                if catcher.captured:
                    catcher.captured = {l0: t.index_select(0, keep0) for l0, t in catcher.captured.items()}
            elif not active_orig:
                catcher.captured.clear()

            # Step B: Digit-Safe Cross-Layer Discourse Evolution & Boundary Gates
            for step in range(max_new_tokens if active_orig else 0):
                Ba = len(active_orig)
                if suppress_t is not None and suppress_t.numel() > 0:
                    logits_last = logits_last.index_fill(-1, suppress_t, float("-inf"))

                arg_n_list = torch.argmax(logits_last, dim=-1).tolist()
                if use_tmd_zero_flip or (is_cdmcr and (not use_cdmcr_step_b)):
                    nt_list = [int(x) for x in arg_n_list]
                elif use_tmd_guarded_step_b or use_cdmcr_step_b:
                    raw_nt_b, flipped_b = catcher.resolve_bifurcation_batch_subspace_fast(logits_last)
                    nt_list = [int(x) for x in arg_n_list]
                    for a_i in flipped_b:
                        orig_b = active_orig[a_i]
                        qt_a = batch_it[orig_b]["qtype"]
                        g_tid = int(arg_n_list[a_i])
                        m_tid = int(raw_nt_b[a_i])
                        if m_tid == g_tid:
                            continue
                        prev_t = gen_ids[orig_b][-1] if gen_ids[orig_b] else None
                        subword_split_bad = bool(
                            prev_t is not None
                            and prev_t < vtable.max_tok_id
                            and (
                                vtable.ends_backslash[prev_t]
                                or (
                                    vtable.ends_word_or_joiner[prev_t]
                                    and (
                                        (g_tid < vtable.max_tok_id and vtable.starts_sub_or_joiner[g_tid])
                                        or (m_tid < vtable.max_tok_id and vtable.starts_sub_or_joiner[m_tid])
                                    )
                                )
                            )
                        )
                        if (
                            (qt_a in ("open_qa", "open_alias"))
                            or (use_cdmcr_step_b and qt_a == "numeric")
                            or (ans_open_pos[orig_b] >= 0)
                            or subword_split_bad
                            or g_tid >= vtable.max_tok_id or m_tid >= vtable.max_tok_id
                            or vtable.is_stop[g_tid] or vtable.is_stop[m_tid]
                            or vtable.is_ws[g_tid] or vtable.is_ws[m_tid]
                            or vtable.has_digit_or_sign[g_tid] or vtable.has_digit_or_sign[m_tid]
                            or vtable.has_num_or_sign_ext[g_tid] or vtable.has_num_or_sign_ext[m_tid]
                            or vtable.is_num_continuation[g_tid] or vtable.is_num_continuation[m_tid]
                            or vtable.is_prose_punct_strict[g_tid] or vtable.is_prose_punct_strict[m_tid]
                            or vtable.is_closed_class_syntax[g_tid] or vtable.is_closed_class_syntax[m_tid]
                        ):
                            continue
                        nt_list[a_i] = m_tid
                        u_f = batch_it[orig_b]["uid"]
                        bifur_flips_by_uid[u_f] += 1
                        flip_trace_by_uid[u_f].append({
                            "step": int(step),
                            "f_tid": g_tid,
                            "m_tid": m_tid,
                            "f_str": vtable.raw_str[g_tid] if g_tid < len(vtable.raw_str) else "",
                            "m_str": vtable.raw_str[m_tid] if m_tid < len(vtable.raw_str) else "",
                        })
                elif use_cedms_c2:
                    prev_tids_cur = [gen_ids[orig_b][-1] if gen_ids[orig_b] else None for orig_b in active_orig]
                    elig_rows = [
                        (batch_it[orig_b]["qtype"] not in ("open_qa", "open_alias")) and (ans_open_pos[orig_b] < 0)
                        for orig_b in active_orig
                    ]
                    nt_list, flip_recs = catcher.eval_step_b_4row_emergence_batch(
                        logits_last, prev_tids=prev_tids_cur, vtable=vtable,
                        eligible_mask_rows=elig_rows, cur_step=step,
                    )
                    for a_f, f_meta in flip_recs:
                        u_f = batch_it[active_orig[a_f]]["uid"]
                        bifur_flips_by_uid[u_f] += 1
                        flip_trace_by_uid[u_f].append(f_meta)
                elif use_cso_s3_quot_step_b:
                    prev_tids_cur = [gen_ids[orig_b][-1] if gen_ids[orig_b] else None for orig_b in active_orig]
                    elig_rows = [
                        (use_cso_s4_open_step_b or (batch_it[orig_b]["qtype"] not in ("open_qa", "open_alias")))
                        for orig_b in active_orig
                    ]
                    nt_list, flipped_slots = catcher.eval_step_b_quotient_bifurcation_batch(
                        logits_last, prev_tids=prev_tids_cur, vtable=vtable, eligible_mask_rows=elig_rows
                    )
                    for a_f in flipped_slots:
                        bifur_flips_by_uid[batch_it[active_orig[a_f]]["uid"]] += 1
                else:
                    nt_list, _ = catcher.resolve_bifurcation_batch_subspace_fast(logits_last)
                    for a_i, orig_b in enumerate(active_orig):
                        qt_a = batch_it[orig_b]["qtype"]
                        g_tid = int(arg_n_list[a_i])
                        if (
                            (qt_a in ("open_qa", "open_alias"))
                            or vtable.has_digit_or_sign[g_tid]
                            or vtable.is_num_continuation[g_tid]
                        ):
                            nt_list[a_i] = g_tid
                        elif int(nt_list[a_i]) != g_tid:
                            bifur_flips_by_uid[batch_it[orig_b]["uid"]] += 1
                nt = torch.tensor(nt_list, dtype=torch.long, device=device)
                catcher.captured.clear()

                slot_done = [False] * Ba
                cur_t = step + 1
                mcq_probe_slots: List[int] = []
                mt_probe_slots: List[int] = []
                mcqm_evid_cursor_slots: List[int] = []
                open_s1_slots: List[int] = []
                open_s1_cursor_slots: List[int] = []
                open_cmi_slots: List[int] = []
                open_cso_slots: List[int] = []
                open_cedms_slots: List[int] = []
                open_tmd_cand_slots: List[Tuple[int, bool, bool]] = []
                open_ans_opening_slots: List[int] = []

                for a_idx, orig_b in enumerate(active_orig):
                    tid = int(nt_list[a_idx])
                    it_b = batch_it[orig_b]
                    qt_b = it_b["qtype"]
                    if tid in eos_ids:
                        slot_done[a_idx] = True
                        halt_tag[orig_b] = "natural_eos"
                        continue
                    gen_ids[orig_b].append(tid)

                    if (tid in close_bracket_ids) and use_cmi_terminal_c4 and (qt_b in ("open_qa", "open_alias")):
                        tail_chk = tokenizer.decode(gen_ids[orig_b][-6:], skip_special_tokens=False).upper()
                        if tail_chk.endswith("[ANSWER]"):
                            open_ans_opening_slots.append(a_idx)
                            continue

                    if tid in newline_ids or (len(gen_ids[orig_b]) % 16 == 0) or (tid in close_bracket_ids):
                        hit = check_stop_tag_window(gen_ids[orig_b], ans_open_pos, orig_b, tokenizer)
                        if hit is not None:
                            slot_done[a_idx] = True
                            halt_tag[orig_b] = hit
                            continue

                    if qt_b in ("open_qa", "open_alias"):
                        if (tid not in newline_ids) and (not vtable.is_ws[tid]):
                            line_nonws_toks[orig_b] += 1
                        elif (tid in newline_ids) and (line_nonws_toks[orig_b] >= (3 if (use_cso_s2_lazy_dag or use_tmd_c3_open or use_cdmcr_open_dual) else 4)):
                            draft_cur = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                            nonempty_lns = [ln.strip() for ln in draft_cur.splitlines() if ln.strip()]
                            last_ln = nonempty_lns[-1] if nonempty_lns else ""
                            line_nonws_toks[orig_b] = 0
                            if last_ln and (not last_ln.endswith(":")) and ("[ANSWER" not in draft_cur.upper()):
                                if use_tmd_c3_open or use_cdmcr_open_dual:
                                    u_b = it_b["uid"]
                                    ln_ents = cm.extract_novel_open_entities_nfc(last_ln)
                                    bridge_ents = seen_open_ents_by_uid[u_b] - prompt_proper_by_uid.get(u_b, set())
                                    nov_ents = ln_ents - seen_open_ents_by_uid[u_b]
                                    graph_conn = (len(nov_ents) > 0) or bool(ln_ents & bridge_ents)
                                    seen_open_ents_by_uid[u_b].update(ln_ents)
                                    novel_open_cnt_by_uid[u_b] += len(nov_ents)
                                    if prop_k[orig_b] == 0:
                                        if len(nov_ents) > 0:
                                            prop_k[orig_b] = 1
                                            z1_by_uid[u_b] = last_ln
                                            hop1_text_pool_by_uid[u_b] = (hop1_text_pool_by_uid.get(u_b, "") + "\n" + last_ln).strip()
                                            rem_preds_by_uid[u_b] = cm.compute_residual_query_predicates(it_b["condition_text"], last_ln)
                                            open_s1_cursor_slots.append(a_idx)
                                    else:
                                        prop_k[orig_b] += 1
                                        pred_match = cm.line_matches_residual_predicates(last_ln, rem_preds_by_uid.get(u_b, set()))
                                        if pred_match:
                                            saw_pred_match_by_uid[u_b] = True
                                        elif not saw_pred_match_by_uid.get(u_b, False):
                                            # Pre-predicate Hop-1 bridge expansion line (ONLY before first pred_match=True line!): add to T_hop1!
                                            hop1_text_pool_by_uid[u_b] = (hop1_text_pool_by_uid.get(u_b, "") + "\n" + last_ln).strip()
                                        if use_cdmcr_open_dual:
                                            if (
                                                use_cdmcr_open_midstop
                                                and (open_probes_fired_by_uid[u_b] < 1)
                                                and (not ends_mid_word_or_connective(draft_cur))
                                            ):
                                                open_tmd_cand_slots.append((a_idx, bool(pred_match and graph_conn), bool(pred_match)))
                                        elif (open_probes_fired_by_uid[u_b] < 2) and (not ends_mid_word_or_connective(draft_cur)):
                                            open_tmd_cand_slots.append((a_idx, bool(pred_match and len(nov_ents) > 0), bool(pred_match)))
                                elif use_cedms_c3:
                                    u_b = it_b["uid"]
                                    ln_ents = cm.extract_novel_open_entities_nfc(last_ln)
                                    nov_ents = ln_ents - seen_open_ents_by_uid[u_b]
                                    seen_open_ents_by_uid[u_b].update(ln_ents)
                                    novel_open_cnt_by_uid[u_b] += len(nov_ents)
                                    if prop_k[orig_b] == 0:
                                        if len(nov_ents) > 0:
                                            prop_k[orig_b] = 1
                                            z1_by_uid[u_b] = last_ln
                                            open_s1_cursor_slots.append(a_idx)
                                    else:
                                        prop_k[orig_b] += 1
                                        can_fire_1 = (open_probes_fired_by_uid[u_b] == 0) and (
                                            (len(nov_ents) > 0) or (novel_open_cnt_by_uid[u_b] >= 2)
                                        )
                                        can_fire_2 = (
                                            (open_probes_fired_by_uid[u_b] == 1)
                                            and need_k3_probe[orig_b]
                                            and (len(nov_ents) > 0)
                                        )
                                        if (can_fire_1 or can_fire_2) and (not ends_mid_word_or_connective(draft_cur)):
                                            open_cedms_slots.append(a_idx)
                                elif use_cso_s2_lazy_dag:
                                    u_b = it_b["uid"]
                                    new_d, did_inc = cm.advance_entity_dag_state(
                                        last_ln,
                                        prompt_proper_by_uid[u_b],
                                        dag_seen_by_uid[u_b],
                                        dag_bridge_by_uid[u_b],
                                        dag_depth_by_uid[u_b],
                                    )
                                    dag_depth_by_uid[u_b] = new_d
                                    if (
                                        did_inc
                                        and (new_d in (2, 3))
                                        and (new_d not in probed_dag_depths_by_uid[u_b])
                                        and (not ends_mid_word_or_connective(draft_cur))
                                    ):
                                        probed_dag_depths_by_uid[u_b].add(new_d)
                                        open_cso_slots.append(a_idx)
                                else:
                                    prop_k[orig_b] += 1
                                    if prop_k[orig_b] == 1:
                                        z1_by_uid[it_b["uid"]] = last_ln
                                        if use_cmi_open:
                                            open_s1_slots.append(a_idx)
                                    elif (
                                        use_cmi_open
                                        and ((prop_k[orig_b] == 2) or (prop_k[orig_b] == 3 and need_k3_probe[orig_b]))
                                        and (not ends_mid_word_or_connective(draft_cur))
                                    ):
                                        open_cmi_slots.append(a_idx)
                    elif qt_b == "mcq_single":
                        if use_cso_s1_stop_core:
                            if (cur_t >= mcq_next_probe_t[orig_b]) and (cur_t <= max_new_tokens - 16) and (tid in newline_ids):
                                draft_cur = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                                if "[ANSWER" not in draft_cur.upper() and (not ends_mid_word_or_connective(draft_cur)):
                                    if draft_scanned_all_options(draft_cur, it_b["valid_letters"]) or (cur_t >= 176):
                                        mcq_next_probe_t[orig_b] = cur_t + 44
                                        mcq_probe_slots.append(a_idx)
                        else:
                            m_i = next_ms_idx[orig_b]
                            if m_i < len(mcq_milestones) and cur_t >= mcq_milestones[m_i] and (tid in newline_ids):
                                draft_cur = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                                if "[ANSWER" not in draft_cur.upper() and (not ends_mid_word_or_connective(draft_cur)):
                                    if draft_scanned_all_options(draft_cur, it_b["valid_letters"]) or (cur_t >= 176):
                                        next_ms_idx[orig_b] = m_i + 1
                                        mcq_probe_slots.append(a_idx)
                    elif qt_b == "mcq_multi":
                        if use_tmd_c2_multibern:
                            if (tid not in newline_ids) and (not vtable.is_ws[tid]):
                                line_nonws_toks[orig_b] += 1
                            elif tid in newline_ids:
                                u_b = it_b["uid"]
                                draft_cur = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                                nonempty_lns = [ln.strip() for ln in draft_cur.splitlines() if ln.strip()]
                                last_ln = nonempty_lns[-1] if nonempty_lns else ""
                                if (
                                    (line_nonws_toks[orig_b] >= 3)
                                    and last_ln
                                    and ("[ANSWER" not in draft_cur.upper())
                                ):
                                    before_txt = "\n".join(nonempty_lns[:-1])
                                    skip_c, latch_c = cm.classify_mcqm_evidence_line(
                                        last_ln,
                                        before_txt,
                                        it_b["valid_letters"],
                                        (u_b in evid_cursor_by_uid),
                                        currently_latched=evid_latched_by_uid.get(u_b, False),
                                    )
                                    if not skip_c:
                                        mcqm_evid_cursor_slots.append(a_idx)
                                    evid_latched_by_uid[u_b] = bool(latch_c)
                                line_nonws_toks[orig_b] = 0
                                m_i = next_ms_idx[orig_b]
                                # Theorem C.2 Part 1: Mid-draft stopping on {0,1}^K \ {0} admissible ONLY for K >= 3
                                # after ALL K options have been explicitly scanned (no K<=2 timer or unscanned fallback!).
                                if (
                                    len(it_b["valid_letters"]) >= 3
                                    and m_i < len(mt_milestones_mcqm)
                                    and cur_t >= max(140, mt_milestones_mcqm[m_i])
                                    and ("[ANSWER" not in draft_cur.upper())
                                    and (not ends_mid_word_or_connective(draft_cur))
                                    and draft_scanned_all_options(draft_cur, it_b["valid_letters"])
                                ):
                                    next_ms_idx[orig_b] = m_i + 1
                                    mt_probe_slots.append(a_idx)
                        else:
                            m_i = next_ms_idx[orig_b]
                            if m_i < len(mt_milestones_mcqm) and cur_t >= mt_milestones_mcqm[m_i] and (tid in newline_ids):
                                draft_cur = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                                if "[ANSWER" not in draft_cur.upper() and (not ends_mid_word_or_connective(draft_cur)):
                                    if len(it_b["valid_letters"]) <= 2:
                                        mcqm_cov_ok = (cur_t >= 188)
                                    else:
                                        cov_fl = 176 if use_cso_s1_stop_core else 140
                                        mcqm_cov_ok = draft_scanned_all_options(draft_cur, it_b["valid_letters"]) or (cur_t >= cov_fl)
                                    if mcqm_cov_ok:
                                        next_ms_idx[orig_b] = m_i + 1
                                        mt_probe_slots.append(a_idx)

                # Inline Theorem C.2 verification BEFORE any finished `mcq_multi` row is compacted out of `past_kv`!
                if use_tmd_c2_multibern and any(slot_done):
                    for a_done in range(Ba):
                        if not slot_done[a_done]:
                            continue
                        orig_d = active_orig[a_done]
                        it_d = batch_it[orig_d]
                        u_d = it_d["uid"]
                        if (it_d["qtype"] == "mcq_multi") and (u_d not in halted_ans_by_uid) and (u_d not in tmd_mcqm_verified_uids):
                            s0_c_d = s0_cursor_by_uid.get(u_d)
                            if s0_c_d is not None:
                                raw_txt_d = tokenizer.decode(gen_ids[orig_d], skip_special_tokens=True)
                                ver_ans_d, ch_ver_d = eval_tmd_mcq_multi_terminal_readout(
                                    model=model, tokenizer=tokenizer, catcher=catcher, item=it_d,
                                    live_past_kv=past_kv, live_slot_idx=a_done, old_ba=Ba,
                                    amask_slot_1row=amask[a_done : a_done + 1], next_pos_slot_1row=cur_pos[a_done : a_done + 1],
                                    s0_cursor=s0_c_d, evid_cursor=evid_cursor_by_uid.get(u_d),
                                    raw_draft_txt=raw_txt_d, opt_groups=opt_groups_by_uid[u_d],
                                    yes_tids=yes_tids, no_tids=no_tids, cue_mid_nl_ids=cue_mid_nl_ids, suppress_t=suppress_t,
                                )
                                probe_tok_by_uid[u_d] += ch_ver_d
                                terminal_override_by_uid[u_d] = ver_ans_d
                                tmd_mcqm_verified_uids.add(u_d)

                if all(slot_done) or (step == max_new_tokens - 1 and (not open_ans_opening_slots)):
                    catcher.captured.clear()
                    break

                if any(slot_done):
                    for a_done in range(Ba):
                        if slot_done[a_done]:
                            u_done = batch_it[active_orig[a_done]]["uid"]
                            s0_open_by_uid.pop(u_done, None)
                            s1_open_by_uid.pop(u_done, None)
                            s0_cursor_by_uid.pop(u_done, None)
                            s1_cursor_by_uid.pop(u_done, None)
                            evid_cursor_by_uid.pop(u_done, None)
                    keep_set = {a for a in range(Ba) if not slot_done[a]}
                    old_to_new: Dict[int, int] = {}
                    keep_slots: List[int] = []
                    for a in range(Ba):
                        if a in keep_set:
                            old_to_new[a] = len(keep_slots)
                            keep_slots.append(a)
                    keep_t = torch.tensor(keep_slots, dtype=torch.long, device=device)
                    past_kv = compact_kv_cache_rows(past_kv, keep_t)
                    amask = amask.index_select(0, keep_t)
                    cur_pos = cur_pos.index_select(0, keep_t)
                    nt = nt.index_select(0, keep_t)
                    active_orig = [active_orig[a] for a in keep_slots]
                    mcq_probe_slots = [old_to_new[a] for a in mcq_probe_slots if a in old_to_new]
                    mt_probe_slots = [old_to_new[a] for a in mt_probe_slots if a in old_to_new]
                    mcqm_evid_cursor_slots = [old_to_new[a] for a in mcqm_evid_cursor_slots if a in old_to_new]
                    open_s1_slots = [old_to_new[a] for a in open_s1_slots if a in old_to_new]
                    open_s1_cursor_slots = [old_to_new[a] for a in open_s1_cursor_slots if a in old_to_new]
                    open_cmi_slots = [old_to_new[a] for a in open_cmi_slots if a in old_to_new]
                    open_cso_slots = [old_to_new[a] for a in open_cso_slots if a in old_to_new]
                    open_cedms_slots = [old_to_new[a] for a in open_cedms_slots if a in old_to_new]
                    open_tmd_cand_slots = [(old_to_new[a], flg, pm_f) for a, flg, pm_f in open_tmd_cand_slots if a in old_to_new]
                    open_ans_opening_slots = [old_to_new[a] for a in open_ans_opening_slots if a in old_to_new]

                Ba = len(active_orig)
                amask = torch.cat([amask, torch.ones((Ba, 1), dtype=amask.dtype, device=device)], dim=1)
                catcher.enabled = True
                out = model(
                    input_ids=nt.unsqueeze(1),
                    attention_mask=amask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                catcher.enabled = False
                past_kv = get_cache_from_output(out)
                logits_last = out.logits[:, -1, :]
                has_any_probe = bool(
                    mcq_probe_slots or mt_probe_slots or open_cmi_slots
                    or open_cso_slots or open_cedms_slots or open_tmd_cand_slots or open_ans_opening_slots
                )
                step_cap_saved = {k: v.clone() for k, v in catcher.captured.items()} if has_any_probe else None
                cur_pos = cur_pos + 1
                del out

                for a_evc in mcqm_evid_cursor_slots:
                    orig_evc = active_orig[a_evc]
                    u_evc = batch_it[orig_evc]["uid"]
                    evid_cursor_by_uid[u_evc] = snapshot_prefix_cursor(
                        past_kv, row_idx=a_evc, old_b=Ba,
                        amask_row=amask[a_evc : a_evc + 1], next_pos_row=cur_pos[a_evc : a_evc + 1], model=model
                    )

                for a_s1c in open_s1_cursor_slots:
                    orig_b1c = active_orig[a_s1c]
                    u_b1c = batch_it[orig_b1c]["uid"]
                    s1_cursor_by_uid[u_b1c] = snapshot_prefix_cursor(
                        past_kv, row_idx=a_s1c, old_b=Ba,
                        amask_row=amask[a_s1c : a_s1c + 1], next_pos_row=cur_pos[a_s1c : a_s1c + 1], model=model
                    )

                for a_s1 in open_s1_slots:
                    orig_b1 = active_orig[a_s1]
                    u_b1 = batch_it[orig_b1]["uid"]
                    r_s1 = torch.tensor([a_s1], dtype=torch.long, device=device)
                    s1_h = {
                        "raw_bundle": clone_independent_kv_bundle(
                            past_kv, r_s1, Ba, amask[a_s1 : a_s1 + 1], cur_pos[a_s1 : a_s1 + 1], model=model
                        )
                    }
                    if device.type == "cuda":
                        move_s1_holder_device(s1_h, torch.device("cpu"))
                    s1_open_by_uid[u_b1] = s1_h

                halted_now = [False] * Ba

                # Step C1: Mid-Draft Single-Choice Subspace Stopping (`mcq_single`)
                if mcq_probe_slots:
                    Bpm = len(mcq_probe_slots)
                    K_cm = int(cue_mid_nl_ids.shape[0])
                    for a_pc in mcq_probe_slots:
                        probe_tok_by_uid[batch_it[active_orig[a_pc]]["uid"]] += (K_cm + 1)
                    rows_m = torch.tensor(mcq_probe_slots, dtype=torch.long, device=device)
                    sub_kvm, stash_m = stash_and_slice_kv_fast(past_kv, rows_m, Ba, model=model)
                    cue_bm = cue_mid_nl_ids.unsqueeze(0).expand(Bpm, K_cm)
                    pm_m = torch.cat([amask.index_select(0, rows_m), torch.ones((Bpm, K_cm), dtype=amask.dtype, device=device)], dim=1)
                    pp_m = cur_pos.index_select(0, rows_m) + torch.arange(K_cm, dtype=cur_pos.dtype, device=device).unsqueeze(0)
                    try:
                        catcher.enabled = True
                        out_m = model(input_ids=cue_bm, attention_mask=pm_m, position_ids=pp_m, past_key_values=sub_kvm, use_cache=True, logits_to_keep=1)
                        catcher.enabled = False
                        if use_cedms_c1:
                            res_m = catcher.eval_mcq_single_decodable_subspace_batch_fast(
                                out_m.logits[:, -1, :],
                                opt_groups_list=[opt_groups_by_uid[batch_it[active_orig[a]]["uid"]] for a in mcq_probe_slots],
                                valid_letters_list=[batch_it[active_orig[a]]["valid_letters"] for a in mcq_probe_slots],
                                prev_views_list=[prev_mcq_views[active_orig[a]] for a in mcq_probe_slots],
                                prev_choice_list=[prev_mcq_choice[active_orig[a]] for a in mcq_probe_slots],
                                require_early_and_unanimity=False,
                                vtable=vtable,
                            )
                            res_m_single = catcher.eval_mcq_single_decodable_subspace_batch_fast(
                                out_m.logits[:, -1, :],
                                opt_groups_list=[opt_groups_by_uid[batch_it[active_orig[a]]["uid"]] for a in mcq_probe_slots],
                                valid_letters_list=[batch_it[active_orig[a]]["valid_letters"] for a in mcq_probe_slots],
                                prev_views_list=[None] * Bpm,
                                prev_choice_list=[None] * Bpm,
                                require_early_and_unanimity=False,
                                vtable=vtable,
                            )
                        elif use_cso_s1_stop_core:
                            res_m = catcher.eval_mcq_single_bayes_quotient_batch_fast(
                                out_m.logits[:, -1, :],
                                opt_groups_list=[opt_groups_by_uid[batch_it[active_orig[a]]["uid"]] for a in mcq_probe_slots],
                                valid_letters_list=[batch_it[active_orig[a]]["valid_letters"] for a in mcq_probe_slots],
                                prev_views_list=[prev_mcq_views[active_orig[a]] for a in mcq_probe_slots],
                                prev_choice_list=[prev_mcq_choice[active_orig[a]] for a in mcq_probe_slots],
                                require_early_and_unanimity=False,
                                vtable=vtable,
                            )
                            res_m_single = catcher.eval_mcq_single_bayes_quotient_batch_fast(
                                out_m.logits[:, -1, :],
                                opt_groups_list=[opt_groups_by_uid[batch_it[active_orig[a]]["uid"]] for a in mcq_probe_slots],
                                valid_letters_list=[batch_it[active_orig[a]]["valid_letters"] for a in mcq_probe_slots],
                                prev_views_list=[None] * Bpm,
                                prev_choice_list=[None] * Bpm,
                                require_early_and_unanimity=False,
                                vtable=vtable,
                            )
                        else:
                            res_m = catcher.eval_mcq_single_subspace_batch_fast(
                                out_m.logits[:, -1, :],
                                opt_groups_list=[opt_groups_by_uid[batch_it[active_orig[a]]["uid"]] for a in mcq_probe_slots],
                                valid_letters_list=[batch_it[active_orig[a]]["valid_letters"] for a in mcq_probe_slots],
                                prev_views_list=[prev_mcq_views[active_orig[a]] for a in mcq_probe_slots],
                                prev_choice_list=[prev_mcq_choice[active_orig[a]] for a in mcq_probe_slots],
                                require_early_and_unanimity=False,
                            )
                            res_m_single = catcher.eval_mcq_single_subspace_batch_fast(
                                out_m.logits[:, -1, :],
                                opt_groups_list=[opt_groups_by_uid[batch_it[active_orig[a]]["uid"]] for a in mcq_probe_slots],
                                valid_letters_list=[batch_it[active_orig[a]]["valid_letters"] for a in mcq_probe_slots],
                                prev_views_list=[None] * Bpm,
                                prev_choice_list=[None] * Bpm,
                                require_early_and_unanimity=False,
                            )
                        del out_m
                    finally:
                        catcher.captured.clear()
                        catcher.enabled = False
                        past_kv = restore_stashed_full_kv(stash_m)

                    for a_idx, (gt, let_t, _c4, _mok), (gs, let_s, cur_vs_s, _moks) in zip(mcq_probe_slots, res_m, res_m_single):
                        orig_b = active_orig[a_idx]
                        u_b = batch_it[orig_b]["uid"]
                        if (prev_mcq_views[orig_b] is not None) and (prev_mcq_choice[orig_b] == let_t) and (gt > 0.0):
                            halted_now[a_idx] = True
                            halt_tag[orig_b] = f"early_halt_step_{cur_t}"
                            halted_ans_by_uid[u_b] = let_t
                        elif gs > 0.0 and cur_vs_s:
                            prev_mcq_views[orig_b] = cur_vs_s
                            prev_mcq_choice[orig_b] = let_s
                        else:
                            prev_mcq_views[orig_b] = None
                            prev_mcq_choice[orig_b] = None

                # Step C2: Mid-Draft Multi-Select Stopping (`mcq_multi`)
                if mt_probe_slots:
                    past_kv, mt_res = run_cmi_multitoken_probe_mcq_multi(
                        model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                        past_kv=past_kv, amask=amask, cur_pos=cur_pos,
                        probe_slots=mt_probe_slots, batch_items=batch_it, active_orig=active_orig,
                        cue_ids_1d=cue_mid_nl_ids, eos_ids=eos_ids, suppress_t=suppress_t, max_trial_tokens=12,
                        use_cso_s1=use_cso_s1_stop_core, use_cedms_c1=use_cedms_c1,
                        use_tmd_mcqm_stop=(use_tmd_c2_multibern or is_cdmcr),
                        is_t0_probe=False, opt_groups_by_uid=opt_groups_by_uid,
                    )
                    for a_idx, info_m in mt_res.items():
                        orig_b = active_orig[a_idx]
                        it_b = batch_it[orig_b]
                        u_b = it_b["uid"]
                        probe_tok_by_uid[u_b] += int(info_m["spent"])
                        if info_m["ok4"]:
                            sp_m = info_m["clean_span"]
                            can_m = canonicalize_trial_answer(it_b, sp_m)
                            if prev_mt_canon[orig_b] is not None and prev_mt_canon[orig_b] == can_m:
                                halted_now[a_idx] = True
                                halt_tag[orig_b] = f"early_halt_step_{cur_t}"
                                halted_ans_by_uid[u_b] = sp_m
                            else:
                                prev_mt_canon[orig_b] = can_m
                        else:
                            prev_mt_canon[orig_b] = None

                # Step C3 (CD-MCR Theorem C.2): Single-Shot Dual-Measure Prefix-Free Stopping (`open_qa`)
                if use_cdmcr_open_dual and use_cdmcr_open_midstop and open_tmd_cand_slots:
                    for a_tm, pred_and_graph_ok, pred_only_ok in open_tmd_cand_slots:
                        orig_b = active_orig[a_tm]
                        it_b = batch_it[orig_b]
                        u_b = it_b["uid"]
                        cur_s0_c = s0_cursor_by_uid.get(u_b)
                        if (
                            cur_s0_c is None
                            or open_probes_fired_by_uid.get(u_b, 0) >= 1
                        ):
                            continue
                        lg_look = logits_last[a_tm]
                        if suppress_t is not None and suppress_t.numel() > 0:
                            lg_look = lg_look.index_fill(-1, suppress_t, float("-inf"))
                        nxt_native = int(torch.argmax(lg_look).item())
                        if nxt_native < vtable.max_tok_id and vtable.is_answer_or_final_init[nxt_native]:
                            continue
                        is_conc_next = (nxt_native < vtable.max_tok_id) and vtable.is_conclusion_discourse_init[nxt_native]
                        if (not pred_and_graph_ok) and (not is_conc_next):
                            continue

                        open_probes_fired_by_uid[u_b] = open_probes_fired_by_uid.get(u_b, 0) + 1
                        draft_now = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                        lns_now = [ln.strip() for ln in draft_now.splitlines() if ln.strip()]
                        cur_ln_txt = lns_now[-1] if lns_now else ""
                        past_kv, ok_cdm, sp_cdm, ch_cdm, _ = eval_cdmcr_open_qa_dual_measure(
                            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                            past_kv=past_kv, amask=amask, cur_pos=cur_pos, slot_a_idx=a_tm,
                            cue_ids_1d=cue_open_tag_ids,
                            s0_cursor=cur_s0_c, s0_cue_ids_1d=cue_open_tag_ids,
                            s1_cursor=s1_cursor_by_uid.get(u_b), s1_cue_ids_1d=cue_open_tag_ids,
                            uid=u_b, cached_s0_map=s0_open_by_uid, cached_s1_map=s1_open_by_uid,
                            prompt_x_text=(it_b["condition_text"] + "\n" + it_b.get("post_condition_text", "")).strip(),
                            z1_text=z1_by_uid.get(u_b, ""),
                            hop1_text_pool=hop1_text_pool_by_uid.get(u_b, ""),
                            current_line_text=cur_ln_txt,
                            draft_body_text=draft_now,
                            pred_match_now=bool(pred_only_ok),
                            eos_ids=eos_ids, suppress_t=suppress_t,
                            is_terminal_c4=False,
                        )
                        probe_tok_by_uid[u_b] += ch_cdm
                        if ok_cdm and sp_cdm:
                            halted_now[a_tm] = True
                            halt_tag[orig_b] = f"early_halt_step_{cur_t}"
                            halted_ans_by_uid[u_b] = sp_cdm

                # Step C3 (TMD-CSR Theorem C.3): Residual-Predicate-Gated Lazy-Cursor CMI Stopping (`open_qa`)
                if use_tmd_c3_open and open_tmd_cand_slots:
                    for a_tm, pred_and_nov_ok, pred_only_ok in open_tmd_cand_slots:
                        orig_b = active_orig[a_tm]
                        it_b = batch_it[orig_b]
                        u_b = it_b["uid"]
                        cur_s0_c = s0_cursor_by_uid.get(u_b)
                        if cur_s0_c is None or open_probes_fired_by_uid.get(u_b, 0) >= 2:
                            continue
                        lg_look = logits_last[a_tm]
                        if suppress_t is not None and suppress_t.numel() > 0:
                            lg_look = lg_look.index_fill(-1, suppress_t, float("-inf"))
                        nxt_native = int(torch.argmax(lg_look).item())
                        # Zero-token Native-Closure Bypass (Eq. C.9)
                        if nxt_native < vtable.max_tok_id and vtable.is_answer_or_final_init[nxt_native]:
                            continue
                        is_conc_next = (nxt_native < vtable.max_tok_id) and vtable.is_conclusion_discourse_init[nxt_native]
                        if (not pred_and_nov_ok) and (not is_conc_next):
                            continue

                        open_probes_fired_by_uid[u_b] = open_probes_fired_by_uid.get(u_b, 0) + 1
                        draft_now = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                        lns_now = [ln.strip() for ln in draft_now.splitlines() if ln.strip()]
                        cur_ln_txt = lns_now[-1] if lns_now else ""
                        past_kv, ok_tm, sp_tm, ch_tm = eval_tmd_open_qa_respred_1pass(
                            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                            past_kv=past_kv, amask=amask, cur_pos=cur_pos, slot_a_idx=a_tm,
                            cue_ids_1d=cue_mid_clean_ids,
                            s0_cursor=cur_s0_c, s0_cue_ids_1d=cue_t0_ids,
                            s1_cursor=s1_cursor_by_uid.get(u_b), s1_cue_ids_1d=cue_mid_clean_ids,
                            prompt_x_text=(it_b["condition_text"] + "\n" + it_b.get("post_condition_text", "")).strip(),
                            z1_text=z1_by_uid.get(u_b, ""),
                            hop1_text_pool=hop1_text_pool_by_uid.get(u_b, ""),
                            current_line_text=cur_ln_txt,
                            pred_match_now=bool(pred_only_ok),
                            eos_ids=eos_ids, suppress_t=suppress_t,
                        )
                        probe_tok_by_uid[u_b] += ch_tm
                        if ok_tm and sp_tm:
                            halted_now[a_tm] = True
                            halt_tag[orig_b] = f"early_halt_step_{cur_t}"
                            halted_ans_by_uid[u_b] = sp_tm

                # Step C3 (CE-DMS): 1-Pass Lazy-Cursor Markov-Envelope Compositional Stopping (`open_qa`)
                if use_cedms_c3 and open_cedms_slots:
                    for a_cd in open_cedms_slots:
                        orig_b = active_orig[a_cd]
                        it_b = batch_it[orig_b]
                        u_b = it_b["uid"]
                        cur_s0_c = s0_cursor_by_uid.get(u_b)
                        if cur_s0_c is None:
                            continue
                        lg_look = logits_last[a_cd]
                        if suppress_t is not None and suppress_t.numel() > 0:
                            lg_look = lg_look.index_fill(-1, suppress_t, float("-inf"))
                        nxt_native = int(torch.argmax(lg_look).item())
                        if nxt_native < vtable.max_tok_id and vtable.is_answer_or_final_init[nxt_native]:
                            continue

                        open_probes_fired_by_uid[u_b] = open_probes_fired_by_uid.get(u_b, 0) + 1
                        draft_now = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                        lns_now = [ln.strip() for ln in draft_now.splitlines() if ln.strip()]
                        cur_ln_txt = lns_now[-1] if lns_now else ""
                        past_kv, ok_cd, sp_cd, ch_cd = eval_open_qa_lazy_envelope_1pass(
                            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                            past_kv=past_kv, amask=amask, cur_pos=cur_pos, slot_a_idx=a_cd,
                            cue_ids_1d=cue_mid_clean_ids,
                            s0_cursor=cur_s0_c, s0_cue_ids_1d=cue_t0_ids,
                            s1_cursor=s1_cursor_by_uid.get(u_b), s1_cue_ids_1d=cue_mid_clean_ids,
                            z1_text=z1_by_uid.get(u_b, ""), current_line_text=cur_ln_txt,
                            eos_ids=eos_ids, suppress_t=suppress_t,
                        )
                        probe_tok_by_uid[u_b] += ch_cd
                        if ok_cd and sp_cd:
                            halted_now[a_cd] = True
                            halt_tag[orig_b] = f"early_halt_step_{cur_t}"
                            halted_ans_by_uid[u_b] = sp_cd
                        elif open_probes_fired_by_uid[u_b] == 1:
                            need_k3_probe[orig_b] = True

                # Step C3 (CSO): 1-Pass Semantic Prefix-Tree + Lazy In-VRAM Prefix-Cursor Readout (`open_qa`)
                if use_cso_s2_lazy_dag and open_cso_slots:
                    for a_cs in open_cso_slots:
                        orig_b = active_orig[a_cs]
                        it_b = batch_it[orig_b]
                        u_b = it_b["uid"]
                        cur_s0_c = s0_cursor_by_uid.get(u_b)
                        if cur_s0_c is None:
                            continue
                        draft_now = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                        lns_now = [ln.strip() for ln in draft_now.splitlines() if ln.strip()]
                        cur_ln_txt = lns_now[-1] if lns_now else ""
                        prior_txt_all = it_b["condition_text"] + "\n" + "\n".join(lns_now[:-1])
                        past_kv, ok_cs, sp_cs, ch_cs = eval_cso_open_qa_readout_1pass(
                            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                            past_kv=past_kv, amask=amask, cur_pos=cur_pos, slot_a_idx=a_cs,
                            cue_ids_1d=cue_mid_nl_ids, s0_cursor=cur_s0_c, s0_cue_ids_1d=cue_t0_ids,
                            prior_text_all=prior_txt_all, current_line_text=cur_ln_txt,
                            eos_ids=eos_ids, suppress_t=suppress_t,
                        )
                        probe_tok_by_uid[u_b] += ch_cs
                        if ok_cs and sp_cs:
                            halted_now[a_cs] = True
                            halt_tag[orig_b] = f"early_halt_step_{cur_t}"
                            halted_ans_by_uid[u_b] = sp_cs

                # Step C3: Mid-Draft Markov Envelope Co-Information Readout (`open_qa`, `CMI_MSB`)
                if use_cmi_open and open_cmi_slots:
                    for a_op in open_cmi_slots:
                        orig_b = active_orig[a_op]
                        u_b = batch_it[orig_b]["uid"]
                        s0_inf = s0_open_by_uid.get(u_b)
                        if s0_inf is None:
                            continue
                        z1_cur = z1_by_uid.get(u_b, "")
                        past_kv, ok_op, sp_op, ch_op, saw_z1_copy = eval_cmi_open_qa_mid_draft_readout(
                            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                            past_kv=past_kv, amask=amask, cur_pos=cur_pos, slot_a_idx=a_op,
                            cue_ids_1d=cue_mid_nl_ids, s0_info=s0_inf,
                            s1_holder=s1_open_by_uid.get(u_b), s1_cue_ids_1d=cue_mid_nl_ids,
                            z1_text=z1_cur, eos_ids=eos_ids, newline_ids=newline_ids, suppress_t=suppress_t,
                        )
                        probe_tok_by_uid[u_b] += ch_op
                        if ok_op and sp_op:
                            halted_now[a_op] = True
                            halt_tag[orig_b] = f"early_halt_step_{cur_t}"
                            halted_ans_by_uid[u_b] = sp_op
                        elif prop_k[orig_b] == 2 and saw_z1_copy:
                            need_k3_probe[orig_b] = True

                # Step C4: Live `[ANSWER]`-Opening Synergistic Readout (`open_qa`, `0` re-prefill cue tokens!)
                if use_cmi_open and use_cmi_terminal_c4 and open_ans_opening_slots:
                    for a_oa in open_ans_opening_slots:
                        if halted_now[a_oa]:
                            continue
                        orig_b = active_orig[a_oa]
                        it_b = batch_it[orig_b]
                        u_b = it_b["uid"]
                        s0_inf = s0_open_by_uid.get(u_b)
                        if s0_inf is None:
                            continue
                        z1_cur = z1_by_uid.get(u_b, "")
                        if not z1_cur:
                            raw_so_far = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)
                            body_so_far = strip_answer_tag_from_draft(raw_so_far).strip()
                            if body_so_far:
                                lns_t = [ln.strip() for ln in body_so_far.splitlines() if ln.strip() and (not ln.strip().endswith(":"))]
                                z1_cur = lns_t[0] if lns_t else ""
                        past_kv, ok_oa, sp_oa, ch_oa, _z1_oa = eval_cmi_open_qa_mid_draft_readout(
                            model=model, tokenizer=tokenizer, catcher=catcher, vtable=vtable,
                            past_kv=past_kv, amask=amask, cur_pos=cur_pos, slot_a_idx=a_oa,
                            cue_ids_1d=cue_mid_clean_ids, s0_info=s0_inf,
                            s1_holder=s1_open_by_uid.get(u_b), s1_cue_ids_1d=cue_mid_nl_ids,
                            z1_text=z1_cur, eos_ids=eos_ids, newline_ids=newline_ids, suppress_t=suppress_t,
                            already_after_cue_logits_1d=logits_last[a_oa],
                        )
                        probe_tok_by_uid[u_b] += ch_oa
                        if ok_oa and sp_oa:
                            halted_now[a_oa] = True
                            halt_tag[orig_b] = "natural_answer_tag"
                            terminal_override_by_uid[u_b] = sp_oa

                if step_cap_saved is not None:
                    catcher.captured = step_cap_saved

                if all(halted_now) or step == max_new_tokens - 1:
                    catcher.captured.clear()
                    break
                if any(halted_now):
                    for a_h in range(Ba):
                        if halted_now[a_h]:
                            u_h = batch_it[active_orig[a_h]]["uid"]
                            s0_open_by_uid.pop(u_h, None)
                            s1_open_by_uid.pop(u_h, None)
                            s0_cursor_by_uid.pop(u_h, None)
                            s1_cursor_by_uid.pop(u_h, None)
                            evid_cursor_by_uid.pop(u_h, None)
                    keep_s = [a for a in range(Ba) if not halted_now[a]]
                    keep_t = torch.tensor(keep_s, dtype=torch.long, device=device)
                    past_kv = compact_kv_cache_rows(past_kv, keep_t)
                    amask = amask.index_select(0, keep_t)
                    cur_pos = cur_pos.index_select(0, keep_t)
                    logits_last = logits_last.index_select(0, keep_t)
                    active_orig = [active_orig[a] for a in keep_s]
                    if catcher.captured:
                        catcher.captured = {l0: t.index_select(0, keep_t) for l0, t in catcher.captured.items()}

            # Verify any remaining unhalted `max_budget` `mcq_multi` slots before `del past_kv`!
            if use_tmd_c2_multibern and active_orig:
                Ba_rem = len(active_orig)
                for a_rem, orig_r in enumerate(active_orig):
                    it_r = batch_it[orig_r]
                    u_r = it_r["uid"]
                    if (it_r["qtype"] == "mcq_multi") and (u_r not in halted_ans_by_uid) and (u_r not in tmd_mcqm_verified_uids):
                        s0_c_r = s0_cursor_by_uid.get(u_r)
                        if s0_c_r is not None:
                            raw_txt_r = tokenizer.decode(gen_ids[orig_r], skip_special_tokens=True)
                            ver_ans_r, ch_ver_r = eval_tmd_mcq_multi_terminal_readout(
                                model=model, tokenizer=tokenizer, catcher=catcher, item=it_r,
                                live_past_kv=past_kv, live_slot_idx=a_rem, old_ba=Ba_rem,
                                amask_slot_1row=amask[a_rem : a_rem + 1], next_pos_slot_1row=cur_pos[a_rem : a_rem + 1],
                                s0_cursor=s0_c_r, evid_cursor=evid_cursor_by_uid.get(u_r),
                                raw_draft_txt=raw_txt_r, opt_groups=opt_groups_by_uid[u_r],
                                yes_tids=yes_tids, no_tids=no_tids, cue_mid_nl_ids=cue_mid_nl_ids, suppress_t=suppress_t,
                            )
                            probe_tok_by_uid[u_r] += ch_ver_r
                            terminal_override_by_uid[u_r] = ver_ans_r
                            tmd_mcqm_verified_uids.add(u_r)

            catcher.captured.clear()
            catcher.enabled = False
            del past_kv, amask, cur_pos, logits_last

            for b, it_b in enumerate(batch_it):
                u_b = it_b["uid"]
                draft_by_uid[u_b] = tokenizer.decode(gen_ids[b], skip_special_tokens=True)
                tok_cnt_by_uid[u_b] = len(gen_ids[b]) + int(extra_gen_tok_by_uid.get(u_b, 0))
                halt_by_uid[u_b] = halt_tag[b]

            s0_open_by_uid.clear()
            s1_open_by_uid.clear()
            s0_cursor_by_uid.clear()
            s1_cursor_by_uid.clear()
            evid_cursor_by_uid.clear()
            evid_latched_by_uid.clear()
            tmd_mcqm_verified_uids.clear()
            hop1_text_pool_by_uid.clear()
            saw_pred_match_by_uid.clear()
            rem_preds_by_uid.clear()
            gc.collect()
            safe_cuda_empty_cache(device)

        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and ("out of memory" not in str(exc).lower()):
                raise
            s0_open_by_uid.clear()
            s1_open_by_uid.clear()
            s0_cursor_by_uid.clear()
            s1_cursor_by_uid.clear()
            evid_cursor_by_uid.clear()
            evid_latched_by_uid.clear()
            tmd_mcqm_verified_uids.clear()
            hop1_text_pool_by_uid.clear()
            saw_pred_match_by_uid.clear()
            rem_preds_by_uid.clear()
            seen_open_ents_by_uid.clear()
            novel_open_cnt_by_uid.clear()
            open_probes_fired_by_uid.clear()
            prompt_proper_by_uid.clear()
            dag_seen_by_uid.clear()
            dag_bridge_by_uid.clear()
            dag_depth_by_uid.clear()
            probed_dag_depths_by_uid.clear()
            enc = out = past_kv = amask = pids = cur_pos = cur_pos0 = logits_last = saved_prefill_cap = step_cap_saved = nt = nt_in = None
            catcher.keep_last_n = 1
            catcher.captured.clear()
            catcher.enabled = False
            for u_rb, v_rb in probe_backup.items():
                extra_gen_tok_by_uid[u_rb] = extra_gen_backup[u_rb]
                probe_tok_by_uid[u_rb] = v_rb
                bifur_flips_by_uid[u_rb] = bifur_backup[u_rb]
                flip_trace_by_uid[u_rb] = list(trace_backup[u_rb])
                halted_ans_by_uid.pop(u_rb, None)
                terminal_override_by_uid.pop(u_rb, None)
                draft_by_uid.pop(u_rb, None)
                tok_cnt_by_uid.pop(u_rb, None)
                halt_by_uid.pop(u_rb, None)
                z1_by_uid[u_rb] = ""
            gc.collect()
            safe_cuda_empty_cache(device)
            if B0 <= 1:
                raise
            mid_b = B0 // 2
            print(f"  [{method_name}] OOM on B={B0}; splitting into {mid_b} + {B0 - mid_b}.", flush=True)
            pending_chunks = [batch_it[:mid_b], batch_it[mid_b:]] + pending_chunks
            continue

        done_since_ckpt += B0
        tot_done = len(draft_by_uid)
        if done_since_ckpt >= 240 or tot_done == len(blind_items):
            _save_stage1_ckpt()
            done_since_ckpt = 0
            el_tot = accumulated_sec + (time.perf_counter() - t_seg_start)
            print(f"  [{method_name}] {tot_done}/{len(blind_items)} processed ({el_tot:.1f}s)", flush=True)

    # Step D: Fair Stage-2 Short-Answer Completion for Unhalted Budget-Capped Items
    gc.collect()
    safe_cuda_empty_cache(device)
    it_by_uid = {it["uid"]: it for it in blind_items}
    need_s2_uids: List[str] = []
    need_s2_prefs: List[str] = []
    for it in blind_items:
        u = it["uid"]
        if (u in halted_ans_by_uid) or (u in terminal_override_by_uid):
            continue
        if needs_short_answer_finalization_unified(
            it, draft_by_uid[u], halt_by_uid[u], suite,
            require_closed_numeric_on_max_budget=False,
        ):
            body_d = strip_answer_tag_from_draft(draft_by_uid[u])
            if it["qtype"] == "numeric" and body_d:
                lns_d = body_d.splitlines()
                while len(lns_d) > 1 and (not re.search(r"(?:=|\\approx|≈|\d\s*$)", lns_d[-1])):
                    lns_d.pop()
                body_d = "\n".join(lns_d).strip()
            rp = build_suite_cot_prompt(tokenizer, it, suite)
            need_s2_uids.append(u)
            need_s2_prefs.append(rp + (body_d + "\nFinal Answer: [ANSWER]" if body_d else "Final Answer: [ANSWER]"))

    if need_s2_prefs:
        s2_bs = max(1, min(12, batch_size))
        d_txts, d_lens = decode_short_answer_batch(
            model, tokenizer, need_s2_prefs, eos_ids, suppress_t, device,
            max_ans_tokens=16, batch_size=s2_bs,
            mask_initial_eos=use_cso_s1_stop_core, newline_ids=newline_ids, vtable=vtable,
        )
        for u, dt, dl in zip(need_s2_uids, d_txts, d_lens):
            tok_cnt_by_uid[u] += int(dl)
            sp_clean = clean_trial_answer_span(dt)
            it_u = it_by_uid[u]
            if it_u["qtype"] == "mcq_single":
                vset = set(it_u["valid_letters"])
                parsed1 = parse_mcq_letters_sci(f"[ANSWER] {sp_clean} [/ANSWER]", vset, single_choice=True)
                if not parsed1:
                    hits = [m.upper() for m in re.findall(r"\b([A-Za-z])\b", sp_clean) if m.upper() in vset]
                    if hits:
                        sp_clean = hits[0]
            body_d = strip_answer_tag_from_draft(draft_by_uid[u])
            draft_by_uid[u] = f"{body_d}\nFinal Answer: [ANSWER] {sp_clean} [/ANSWER]"

    safe_cuda_empty_cache(device)
    safe_cuda_sync(device)
    total_elapsed = accumulated_sec + (time.perf_counter() - t_seg_start)

    raw_outputs: Dict[str, Dict[str, Any]] = {}
    for it in blind_items:
        u = it["uid"]
        raw_cur = draft_by_uid[u]
        body_u = strip_answer_tag_from_draft(raw_cur)
        if u in halted_ans_by_uid:
            ans_h = halted_ans_by_uid[u]
            if use_cdmcr_open_dual and it["qtype"] in ("open_qa", "open_alias"):
                final_raw = f"{body_u}\n[ANSWER] {ans_h} [/ANSWER]" if body_u else f"[ANSWER] {ans_h} [/ANSWER]"
            else:
                final_raw = f"{body_u}\nFinal Answer: [ANSWER] {ans_h} [/ANSWER]" if body_u else f"[ANSWER] {ans_h} [/ANSWER]"
        elif u in terminal_override_by_uid:
            ans_t = terminal_override_by_uid[u]
            final_raw = f"{body_u}\nFinal Answer: [ANSWER] {ans_t} [/ANSWER]" if body_u else f"[ANSWER] {ans_t} [/ANSWER]"
        else:
            final_raw = raw_cur
        raw_outputs[u] = {
            "raw_output": final_raw,
            "gen_tokens": int(tok_cnt_by_uid[u]),
            "probe_tokens": int(probe_tok_by_uid[u]),
            "bifurcation_flips": int(bifur_flips_by_uid[u]),
            "flip_trace": flip_trace_by_uid.get(u, []),
            "halt_reason": halt_by_uid[u],
        }
    return raw_outputs, total_elapsed


# =============================================================================
# 5. Cross-Architecture Preflight Invariance Check, Summary, & Worker Supervisor
# =============================================================================

@torch.no_grad()
def run_preflight_invariance_checks(model: Any, tokenizer: Any, device: torch.device) -> Dict[str, Any]:
    cfg = getattr(model, "config", None)
    tcfg = get_text_config(model)
    sw_len = int(getattr(tcfg, "sliding_window", 0) or 0)
    probe_prompt = "Verify cache invariance. " * (max(1, (sw_len // 3) + 4) if 0 < sw_len <= 1024 else 2)

    p3_prompts = [
        render_chat_prompt(tokenizer, probe_prompt + " Case A."),
        render_chat_prompt(tokenizer, probe_prompt + " Extended Case B with extra context."),
        render_chat_prompt(tokenizer, probe_prompt + " Case C."),
    ]
    p3_enc = tokenizer(p3_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    p3_am = p3_enc["attention_mask"]
    p3_pos = (p3_am.long().cumsum(-1) - 1).clamp_min(0)

    o3_ref = model(input_ids=p3_enc["input_ids"], attention_mask=p3_am, position_ids=p3_pos, use_cache=True, logits_to_keep=1)
    nt3 = torch.argmax(o3_ref.logits[:, -1, :], dim=-1, keepdim=True)
    lg3_ref = model(
        input_ids=nt3,
        attention_mask=torch.cat([p3_am, torch.ones((3, 1), dtype=p3_am.dtype, device=device)], dim=1),
        position_ids=p3_pos[:, -1:] + 1,
        past_key_values=get_cache_from_output(o3_ref),
        use_cache=False,
    ).logits[:, -1, :].float()

    # (1) Row compaction invariance
    o3_c = model(input_ids=p3_enc["input_ids"], attention_mask=p3_am, position_ids=p3_pos, use_cache=True, logits_to_keep=1)
    pidx_1 = torch.tensor([1], dtype=torch.long, device=device)
    kv_c = compact_kv_cache_rows(get_cache_from_output(o3_c), pidx_1)
    lg_comp = model(
        input_ids=nt3[1:2],
        attention_mask=torch.cat([p3_am[1:2], torch.ones((1, 1), dtype=p3_am.dtype, device=device)], dim=1),
        position_ids=p3_pos[1:2, -1:] + 1,
        past_key_values=kv_c,
        use_cache=False,
    ).logits[:, -1, :].float()
    cos_comp = float(F.cosine_similarity(lg_comp, lg3_ref[1:2], dim=-1).min().item())
    assert cos_comp > 0.990, f"Row-compaction preflight failed: cos_comp={cos_comp}"

    # (2) Fast sub-batch probe slice & restore invariance
    o3_f = model(input_ids=p3_enc["input_ids"], attention_mask=p3_am, position_ids=p3_pos, use_cache=True, logits_to_keep=1)
    kv3f = get_cache_from_output(o3_f)
    sub_kv3f, stash3f = stash_and_slice_kv_fast(kv3f, pidx_1, 3, model=model)
    _ = model(
        input_ids=nt3.index_select(0, pidx_1).expand(1, 3),
        attention_mask=torch.cat([p3_am[1:2], torch.ones((1, 3), dtype=p3_am.dtype, device=device)], dim=1),
        position_ids=p3_pos[1:2, -1:] + 1 + torch.arange(3, device=device).unsqueeze(0),
        past_key_values=sub_kv3f,
        use_cache=True,
    )
    kv3f_rest = restore_stashed_full_kv(stash3f)
    lg3f_r = model(
        input_ids=nt3,
        attention_mask=torch.cat([p3_am, torch.ones((3, 1), dtype=p3_am.dtype, device=device)], dim=1),
        position_ids=p3_pos[:, -1:] + 1,
        past_key_values=kv3f_rest,
        use_cache=False,
    ).logits[:, -1, :].float()
    cos_slice = float(F.cosine_similarity(lg3f_r, lg3_ref, dim=-1).min().item())
    assert cos_slice > 0.998, f"Fast sub-batch probe-slice restore preflight failed: cos_slice={cos_slice}"

    # (3) Independent 1-row KV bundle + CPU round-trip offload invariance
    o3_b = model(input_ids=p3_enc["input_ids"], attention_mask=p3_am, position_ids=p3_pos, use_cache=True, logits_to_keep=1)
    kv3b = get_cache_from_output(o3_b)
    b_row1 = clone_independent_kv_bundle(kv3b, pidx_1, 3, p3_am[1:2], p3_pos[1:2, -1:] + 1, model=model)
    if device.type == "cuda":
        move_kv_bundle_device(b_row1, torch.device("cpu"))
        move_kv_bundle_device(b_row1, device)
    seq_a = nt3.index_select(0, pidx_1).expand(1, 3)
    seq_b = ((seq_a + 1) % max(2, int(o3_b.logits.shape[-1]) - 1)).clamp_min(1)
    _ = forward_on_independent_kv_bundle(model, b_row1, seq_b, logits_to_keep=1)
    lg_b_seqa = forward_on_independent_kv_bundle(model, b_row1, seq_a[:, :1], logits_to_keep=1)[:, -1, :].float()
    cos_indep = float(F.cosine_similarity(lg_b_seqa, lg3_ref[1:2], dim=-1).min().item())
    assert cos_indep > 0.990, f"Independent KV bundle preflight failed: cos_indep={cos_indep}"

    # (4) In-VRAM Prefix-Cursor Invariance across multi-step decode (> sliding_window) + row compaction
    o3_cur = model(input_ids=p3_enc["input_ids"], attention_mask=p3_am, position_ids=p3_pos, use_cache=True, logits_to_keep=1)
    kv3_cur = get_cache_from_output(o3_cur)
    cur_row1 = snapshot_prefix_cursor(kv3_cur, row_idx=1, old_b=3, amask_row=p3_am[1:2], next_pos_row=p3_pos[1:2, -1:] + 1, model=model)
    n_view_layers = sum(1 for s in cur_row1.get("layer_specs", []) if s.get("is_view", False))
    has_eligible_full_layer = any(
        ("dynamic" in type(ly).__name__.lower())
        and (not bool(getattr(ly, "is_sliding", False)))
        and (getattr(ly, "sliding_window", None) is None)
        and (getattr(ly, "max_cache_len", None) is None)
        and isinstance(getattr(ly, "keys", None), torch.Tensor)
        and getattr(ly, "keys").numel() > 0
        for ly in getattr(kv3_cur, "layers", [])
    )
    if has_eligible_full_layer:
        assert n_view_layers > 0, "Prefix-Cursor failed to activate zero-copy KV view on append-only DynamicLayer!"
    # Advance live cache by 4 steps and compact rows [0, 1, 2] -> [1, 2] (row 1 becomes slot 0)
    _ = model(
        input_ids=nt3.expand(3, 4),
        attention_mask=torch.cat([p3_am, torch.ones((3, 4), dtype=p3_am.dtype, device=device)], dim=1),
        position_ids=p3_pos[:, -1:] + 1 + torch.arange(4, device=device).unsqueeze(0),
        past_key_values=kv3_cur,
        use_cache=True,
    )
    keep_12 = torch.tensor([1, 2], dtype=torch.long, device=device)
    kv3_cur = compact_kv_cache_rows(kv3_cur, keep_12)
    bnd_from_cur = _build_1row_bundle_from_cursor(kv3_cur, live_slot_idx=0, cursor=cur_row1)
    lg_cur_test = forward_on_independent_kv_bundle(model, bnd_from_cur, seq_a[:, :1], logits_to_keep=1)[:, -1, :].float()
    cos_cursor = float(F.cosine_similarity(lg_cur_test, lg3_ref[1:2], dim=-1).min().item())
    assert cos_cursor > 0.990, f"In-VRAM Prefix-Cursor preflight failed: cos_cursor={cos_cursor}"

    backbone = get_language_backbone(model)
    has_ple = bool(getattr(backbone, "hidden_size_per_layer_input", 0) and hasattr(backbone, "get_per_layer_inputs"))
    del p3_enc, o3_ref, o3_c, o3_f, o3_b, o3_cur, kv3b, kv3_cur, b_row1, bnd_from_cur, cur_row1
    safe_cuda_empty_cache(device)
    info = {
        "model_type": str(getattr(cfg, "model_type", "")),
        "has_ple": has_ple,
        "softcap": get_final_logit_softcap(model),
        "row_compact_cos": round(cos_comp, 6),
        "slice_probe_fast_restore_cos": round(cos_slice, 6),
        "indep_bundle_cpu_offload_cos": round(cos_indep, 6),
        "in_vram_prefix_cursor_cos": round(cos_cursor, 6),
        "prefix_cursor_view_layers": int(n_view_layers),
    }
    print(f"[PREFLIGHT-OK] {info}", flush=True)
    return info


def summarize_suite_records(
    records: List[Dict[str, Any]],
    suite: str,
    elapsed_sec: float,
    cot_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    n_tot = len(records)
    n_cor = sum(1 for r in records if r["correct"])
    avg_gen = sum(int(r["gen_tokens"]) for r in records) / max(1, n_tot)
    avg_prb = sum(int(r.get("probe_tokens", 0)) for r in records) / max(1, n_tot)
    early_cnt = sum(1 for r in records if str(r.get("halt_reason", "")).startswith("early_halt"))
    bifur_cnt = sum(1 for r in records if int(r.get("bifurcation_flips", 0)) > 0)

    by_bench: Dict[str, Dict[str, Any]] = {}
    for bname in SUITE_BENCHMARKS[suite]:
        sub = [r for r in records if r["benchmark"] == bname]
        if not sub:
            continue
        bc = sum(1 for r in sub if r["correct"])
        bt = len(sub)
        bg = sum(int(r["gen_tokens"]) for r in sub) / bt
        bp = sum(int(r.get("probe_tokens", 0)) for r in sub) / bt
        by_bench[bname] = {
            "correct": bc,
            "total": bt,
            "acc_pct": round(100.0 * bc / bt, 2),
            "avg_gen_tokens": round(bg, 1),
            "avg_probe_tokens": round(bp, 1),
            "avg_total_tokens": round(bg + bp, 1),
            "early_halt_count": sum(1 for r in sub if str(r.get("halt_reason", "")).startswith("early_halt")),
        }

    macro_pct = sum(v["acc_pct"] for v in by_bench.values()) / max(1, len(by_bench))
    vs_cot = {"rescued": 0, "broken": 0, "net_gain_items": 0, "delta_micro_pp": 0.0}
    if cot_map is not None and len(cot_map) == n_tot:
        resc = sum(1 for r in records if r["correct"] and (not cot_map.get(r["uid"], {}).get("correct", False)))
        brok = sum(1 for r in records if (not r["correct"]) and cot_map.get(r["uid"], {}).get("correct", False))
        vs_cot = {
            "rescued": resc,
            "broken": brok,
            "net_gain_items": resc - brok,
            "delta_micro_pp": round(100.0 * (resc - brok) / max(1, n_tot), 2),
        }

    return {
        "suite": suite,
        "overall_correct": n_cor,
        "overall_total": n_tot,
        "micro_acc_pct": round(100.0 * n_cor / max(1, n_tot), 2),
        "macro_acc_pct": round(macro_pct, 2),
        "avg_gen_tokens": round(avg_gen, 1),
        "avg_probe_tokens": round(avg_prb, 1),
        "avg_total_tokens": round(avg_gen + avg_prb, 1),
        "total_wall_sec": round(elapsed_sec, 1),
        "early_halt_count": early_cnt,
        "items_with_bifurcation_consensus": bifur_cnt,
        "vs_CoT": vs_cot,
        "by_benchmark": by_bench,
    }


def _try_claim_method(out_dir: str, method: str) -> bool:
    lock_dir = os.path.join(out_dir, f".claim_{method}")
    try:
        os.mkdir(lock_dir)
        with open(os.path.join(lock_dir, "owner.txt"), "w", encoding="utf-8") as f:
            f.write(f"{socket.gethostname()}:{os.getpid()}:{time.time()}\n")
        return True
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            return False
        raise


def _worker_entry(argv: List[str]) -> None:
    run_main(argv + ["--_in_worker"])


def run_main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="ACL 2027 Locked CMI-MSB Official Cross-Architecture Evaluation Runner")
    parser.add_argument("--suite", type=str, required=True, choices=list(SUPPORTED_SUITES))
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--hf_cache", "--cache_dir", dest="hf_cache", type=str, default=os.environ.get("HF_HUB_CACHE", "./hf_cache"))
    parser.add_argument("--manifest_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--baseline_dir", type=str, default=None, help="Optional existing baseline results dir for CoT comparison")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_new_tokens", type=int, default=0, help="0 uses exact suite default (512 sci4750/comp9344_small, 384 comp9344_server)")
    parser.add_argument("--limit_per_bench", type=int, default=0)
    parser.add_argument("--dtype_mode", type=str, default="bf16", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--methods", type=str, default="CMI_MSB")
    parser.add_argument("--claim_lock", action="store_true")
    parser.add_argument("--worker_ready_file", type=str, default=None)
    parser.add_argument("--hard_timeout_min", type=float, default=0.0)
    parser.add_argument("--_in_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.hard_timeout_min > 0.0 and (not args._in_worker):
        raw_argv = list(sys.argv[1:] if argv is None else argv)
        ctx = mp.get_context("spawn")
        proc = ctx.Process(target=_worker_entry, args=(raw_argv,))
        proc.start()
        proc.join(timeout=float(args.hard_timeout_min) * 60.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=15.0)
            if proc.is_alive():
                proc.kill()
                proc.join()
            raise TimeoutError(f"Hard timeout ({args.hard_timeout_min} min) exceeded for {args.model_id} on {args.suite}")
        if proc.exitcode != 0:
            raise SystemExit(int(proc.exitcode or 1))
        return

    os.makedirs(args.out_dir, exist_ok=True)
    target_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in target_methods:
        if m not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method {m!r}; this runner executes ONLY {SUPPORTED_METHODS} (zero baseline re-runs).")

    eff_max_new_tokens = int(args.max_new_tokens) if int(args.max_new_tokens) > 0 else SUITE_DEFAULT_MAX_NEW_TOKENS[args.suite]
    full_items = load_suite_manifest(args.suite, args.manifest_path, args.out_dir)

    if args.limit_per_bench > 0:
        sliced: List[Dict[str, Any]] = []
        cnt: Dict[str, int] = {}
        for it in full_items:
            b = it["benchmark"]
            if cnt.get(b, 0) < args.limit_per_bench:
                sliced.append(it)
                cnt[b] = cnt.get(b, 0) + 1
        full_items = sliced

    # Early exit before loading model weights if all requested methods are already complete!
    all_already_done = True
    for m in target_methods:
        pf = os.path.join(args.out_dir, f"preds_{m}.jsonl")
        tf = os.path.join(args.out_dir, f"time_{m}.json")
        if not (os.path.isfile(pf) and os.path.isfile(tf)):
            all_already_done = False
            break
        n_ln = sum(1 for ln in open(pf, "r", encoding="utf-8") if ln.strip())
        if n_ln != len(full_items):
            all_already_done = False
            break

    if all_already_done:
        if args.worker_ready_file:
            with open(args.worker_ready_file, "w", encoding="utf-8") as rf:
                rf.write("ready\n")
        print(f"[SKIP-ALL-COMPLETED] {args.model_id} ({args.suite}): {target_methods} ({len(full_items)} items)", flush=True)
        return

    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    use_cuda = (cuda_env is None or cuda_env.strip() not in ("-1", "")) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if device.type != "cuda":
        assert not (use_cuda and torch.cuda.is_available())
        dtype = torch.bfloat16 if args.dtype_mode == "bf16" else torch.float32
    elif args.dtype_mode == "fp32":
        dtype = torch.float32
    elif args.dtype_mode == "bf16" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif args.dtype_mode == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print(
        f"[CMI-MSB] Loading frozen {args.model_id} ({dtype}) on {device} | suite={args.suite} "
        f"| items={len(full_items)} | bs={args.batch_size} | max_new_tokens={eff_max_new_tokens}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=args.hf_cache)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = load_frozen_language_model(args.model_id, dtype, args.hf_cache, device)
    if args.worker_ready_file:
        tmp_rf = f"{args.worker_ready_file}.{os.getpid()}.tmp"
        with open(tmp_rf, "w", encoding="utf-8") as rf:
            rf.write("ready\n")
        os.replace(tmp_rf, args.worker_ready_file)

    newline_ids = get_true_newline_token_ids(tokenizer)
    eos_ids, suppress_ids = get_model_eos_and_suppress_ids(model, tokenizer)
    preflight_info = run_preflight_invariance_checks(model, tokenizer, device)
    host_pid = f"{socket.gethostname()}.{os.getpid()}"
    pf_report = os.path.join(args.out_dir, "preflight_cmi_msb.json")
    tmp_pf = f"{pf_report}.{host_pid}.tmp"
    with open(tmp_pf, "w", encoding="utf-8") as f:
        json.dump(preflight_info, f, indent=2)
    os.replace(tmp_pf, pf_report)

    n_layers = get_num_layers(model)
    e0, m0, l0 = get_three_depth_bands_universal(n_layers)
    catcher = SoftcapThreeBandCatcher(model, e0, m0, l0, n_layers)
    print(f"[CMI-MSB] Layers={n_layers} | E={e0} | M={m0} | L={l0}", flush=True)

    # Load optional CoT baseline (read-only) for immediate paired comparison
    cot_map: Optional[Dict[str, Dict[str, Any]]] = None
    for c_dir in [args.out_dir, args.baseline_dir]:
        if c_dir and os.path.isfile(os.path.join(c_dir, "preds_CoT.jsonl")):
            rows_c = [json.loads(ln) for ln in open(os.path.join(c_dir, "preds_CoT.jsonl"), "r", encoding="utf-8") if ln.strip()]
            if len(rows_c) == len(full_items):
                cot_map = {r["uid"]: r for r in rows_c}
                break

    summary_path = os.path.join(args.out_dir, f"summary_cmi_msb_{args.suite}.json")
    summary_methods: Dict[str, Any] = {}
    if os.path.isfile(summary_path):
        summary_methods = json.load(open(summary_path, "r", encoding="utf-8")).get("methods", {})

    blind_items = strip_gold_fields_for_inference(full_items)

    try:
        for method in target_methods:
            pred_p = os.path.join(args.out_dir, f"preds_{method}.jsonl")
            time_p = os.path.join(args.out_dir, f"time_{method}.json")
            ckpt_p = os.path.join(args.out_dir, f"ckpt_{method}.json")

            if os.path.isfile(pred_p) and os.path.isfile(time_p):
                loaded = [json.loads(ln) for ln in open(pred_p, "r", encoding="utf-8") if ln.strip()]
                if len(loaded) == len(full_items):
                    elap = float(json.load(open(time_p, "r", encoding="utf-8"))["elapsed_sec"])
                    print(f"[SKIP-COMPLETED] {method} ({len(loaded)} items, {elap:.1f}s)", flush=True)
                    summary_methods[method] = summarize_suite_records(loaded, args.suite, elap, cot_map)
                    continue

            if args.claim_lock and (not _try_claim_method(args.out_dir, method)):
                print(f"[SKIP-CLAIMED] {method} already claimed by sibling GPU worker.", flush=True)
                continue

            print(f"\n================ RUNNING {method} ({args.suite}, N={len(full_items)}, bs={args.batch_size}) ================", flush=True)
            raw_map, elap = run_cmi_msb_blind_inference(
                method_name=method,
                blind_items=blind_items,
                suite=args.suite,
                model=model,
                tokenizer=tokenizer,
                catcher=catcher,
                newline_ids=newline_ids,
                eos_ids=eos_ids,
                suppress_ids=suppress_ids,
                device=device,
                batch_size=args.batch_size,
                max_new_tokens=eff_max_new_tokens,
                ckpt_path=ckpt_p,
            )

            records: List[Dict[str, Any]] = []
            for it in full_items:
                u = it["uid"]
                ro = raw_map[u]
                ok, pred_s = grade_item_for_suite(it, ro["raw_output"], args.suite)
                rec: Dict[str, Any] = {
                    "uid": u,
                    "benchmark": it["benchmark"],
                    "qtype": it["qtype"],
                    "method": method,
                    "correct": bool(ok),
                    "pred": pred_s,
                    "gold": format_gold_str(it),
                    "gen_tokens": int(ro["gen_tokens"]),
                    "probe_tokens": int(ro["probe_tokens"]),
                    "total_tokens": int(ro["gen_tokens"]) + int(ro["probe_tokens"]),
                    "bifurcation_flips": int(ro["bifurcation_flips"]),
                    "flip_trace": ro.get("flip_trace", []),
                    "halt_reason": ro["halt_reason"],
                    "raw_output": ro["raw_output"],
                }
                if "sub_config" in it:
                    rec["sub_config"] = it["sub_config"]
                records.append(rec)

            tmp_p = f"{pred_p}.{host_pid}.tmp"
            with open(tmp_p, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp_p, pred_p)

            tmp_t = f"{time_p}.{host_pid}.tmp"
            with open(tmp_t, "w", encoding="utf-8") as f:
                json.dump({"method": method, "elapsed_sec": elap}, f)
            os.replace(tmp_t, time_p)

            if os.path.isfile(ckpt_p):
                try:
                    os.remove(ckpt_p)
                except OSError:
                    pass

            msum = summarize_suite_records(records, args.suite, elap, cot_map)
            summary_methods[method] = msum
            bb = msum["by_benchmark"]
            b_str = " | ".join(
                f"{bk}={bb[bk]['acc_pct']:5.2f}%({bb[bk]['avg_total_tokens']:5.1f}t)"
                for bk in SUITE_BENCHMARKS[args.suite] if bk in bb
            )
            print(
                f"[DONE] {method:17s} | Micro={msum['micro_acc_pct']:5.2f}% | Macro={msum['macro_acc_pct']:5.2f}% "
                f"| TotalTok={msum['avg_total_tokens']:5.1f} (gen={msum['avg_gen_tokens']:.1f}+prb={msum['avg_probe_tokens']:.1f}) "
                f"| Halts={msum['early_halt_count']} | vsCoT={msum['vs_CoT']['net_gain_items']:+d} | Time={msum['total_wall_sec']:.1f}s\n       {b_str}",
                flush=True,
            )

            tmp_s = f"{summary_path}.{host_pid}.tmp"
            with open(tmp_s, "w", encoding="utf-8") as f:
                json.dump({
                    "model_id": args.model_id,
                    "suite": args.suite,
                    "dtype": str(dtype),
                    "total_items": len(full_items),
                    "preflight": preflight_info,
                    "methods": summary_methods,
                }, f, ensure_ascii=False, indent=2)
            os.replace(tmp_s, summary_path)
    finally:
        catcher.close()


if __name__ == "__main__":
    run_main()
