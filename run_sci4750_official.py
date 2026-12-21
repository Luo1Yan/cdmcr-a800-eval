#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ACL 2027 Official Science 4,750-Item Evaluation Suite (`Gemma-4` + `Qwen3.5` Cross-Architecture Edition).

Official Benchmarks (`N = 4,750` items total, zero sub-sampling, 100% deterministic grading):
  1. `MedQA_USMLE` (`openlifescienceai/medqa` official `test` split = `1,273` items)
  2. `SciBench` (`xw27/scibench` full official corpus = `692` items)
  3. `ChemBench` (`jablonkagroup/ChemBench` all 9 official configs = `2,785` items)

Main-Table 9 Methods (matching Table 1 of `main.tex`, `Chain_of_Draft` removed):
  1. `Direct`           - Direct final answer without intermediate reasoning
  2. `CoT`              - Standard Chain-of-Thought (Wei et al., NeurIPS 2022)
  3. `Ours_Final`       - Cross-Layer Consensus Readout (CCR, Proposed Final Method)
  4. `Dynamic_Shortcut` - Step-mean hidden convergence & entropy fast-exit CoT (ACL 2026)
  5. `PID_Steering`     - Feedback-controlled hidden-state activation steering (ICLR 2026)
  6. `Self_Ask`         - Explicit sub-question decomposition & answering (Press et al., EMNLP 2023)
  7. `Plan_and_Solve`   - Plan-and-Solve+ zero-shot reasoning (Wang et al., ACL 2023)
  8. `DoLa`             - Dynamic premature-vs-mature layer contrastive decoding (Chuang et al., ICLR 2024)
  9. `Soft_Thinking`    - Continuous concept-space probability-weighted embedding reasoning (Zhang et al., NeurIPS 2025)
"""

import argparse
import errno
import gc
import json
import math
import multiprocessing as mp
import os
import re
import socket
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    AutoModelForMultimodalLM = None


BENCHMARK_ORDER = ("MedQA_USMLE", "SciBench", "ChemBench")

MAIN_9_METHODS = [
    "Direct",
    "CoT",
    "Ours_Final",
    "Dynamic_Shortcut",
    "PID_Steering",
    "Self_Ask",
    "Plan_and_Solve",
    "DoLa",
    "Soft_Thinking",
]

ALL_SUPPORTED_METHODS = MAIN_9_METHODS + [
    "Ours_FullLen",
    "Ours_NoDeepReadout",
]

CONCISE_COT_INSTRUCTION = (
    "Reason step by step concisely through the key scientific conditions, equations, or clinical evidence "
    "(keep your reasoning focused and under 250 words, one step per line), then state your final answer inside [ANSWER] ... [/ANSWER]."
)

METHOD_INSTRUCTIONS: Dict[str, str] = {
    "Direct": (
        "Do NOT write intermediate reasoning steps. Output the final answer immediately in the required [ANSWER] ... [/ANSWER] tag."
    ),
    "CoT": CONCISE_COT_INSTRUCTION,
    "Self_Ask": (
        "Solve this concisely (under 250 words) by asking and answering explicit follow-up sub-questions before concluding.\n"
        "Use the format:\n"
        "Are follow up questions needed here: Yes.\n"
        "Follow up: <sub-question 1>\n"
        "Intermediate answer: <answer 1>\n"
        "Follow up: <sub-question 2>\n"
        "Intermediate answer: <answer 2>\n"
        "So the final answer is: [ANSWER] ... [/ANSWER]"
    ),
    "Plan_and_Solve": (
        "Let's first understand the problem, extract relevant variables and their corresponding numerals or scientific conditions, "
        "and devise a concise plan. Then, let's carry out the plan, calculate intermediate results step by step "
        "(pay close attention to calculation, signs, and units, keeping total reasoning under 250 words), "
        "and state your final answer inside [ANSWER] ... [/ANSWER]."
    ),
    "DoLa": CONCISE_COT_INSTRUCTION,
    "Soft_Thinking": CONCISE_COT_INSTRUCTION,
    "PID_Steering": CONCISE_COT_INSTRUCTION,
    "Dynamic_Shortcut": CONCISE_COT_INSTRUCTION,
    "Ours_Final": CONCISE_COT_INSTRUCTION,
    "Ours_FullLen": CONCISE_COT_INSTRUCTION,
    "Ours_NoDeepReadout": CONCISE_COT_INSTRUCTION,
}

_FALLBACK_PREFIX_RE = re.compile(
    r"^(?:so\s+)?(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*",
    flags=re.IGNORECASE,
)


# =============================================================================
# 1. Safe CUDA Sync & Official Deterministic Science Grader (4,750 Items)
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


def normalize_minus_and_commas(s: str) -> str:
    return (
        s.replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace(",", "")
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


def extract_answer_span(text: str) -> str:
    if not text:
        return ""
    matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return clean_extracted_span(matches[-1])
    open_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", text, flags=re.IGNORECASE)
    if open_matches:
        return clean_extracted_span(open_matches[-1])
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return clean_extracted_span(boxed[-1])
    tail_lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not tail_lines:
        return ""
    return clean_extracted_span(tail_lines[-1])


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


_MULTI_LIST_ALLOWED_WORDS = frozenset({"and", "or", "option", "options", "choice", "choices"})
_CHEM_INLINE_RE = re.compile(r"\[START_SMILES\].*?\[END_SMILES\]|\\ce\{[^{}]*\}", flags=re.IGNORECASE | re.DOTALL)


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


def parse_mcq_letters(raw_text: str, valid_letters: Set[str], single_choice: bool) -> Set[str]:
    """
    Extracts single-choice (`MedQA_USMLE`) or multi-choice (`ChemBench`) option letters without
    false-matching English article 'A', chemical SMILES `(C)` branches, or `A-1, B-4` pairings.
    """
    if not raw_text:
        return set()
    explicit_matches = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", raw_text, flags=re.IGNORECASE | re.DOTALL)
    if not explicit_matches:
        explicit_matches = re.findall(r"\[ANSWER\]\s*([^\n\[]+)", raw_text, flags=re.IGNORECASE)
    if not explicit_matches:
        explicit_matches = re.findall(r"\\boxed\{([^{}]+)\}", raw_text)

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
            # Multi-choice (`ChemBench`): distinguish `A. B` echoed single option vs `A, C` pure letter list vs echoed multi-option prose
            single_echo_m = re.match(
                r"^\s*(?:\*\*|__|['\"`])*\s*([A-Z])\s*\.\s+.+$",
                ans_box_raw,
            )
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
        tail = _CHEM_INLINE_RE.sub(" ", raw_text[-260:])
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

    if not candidates and len(raw_text.strip()) <= 20 and _is_pure_letter_list(raw_text.strip(), valid_letters):
        tokens = re.findall(r"\b([A-Za-z])\b", raw_text.strip())
        candidates = [t.upper() for t in tokens if t.upper() in valid_letters]

    if not candidates:
        return set()
    if single_choice:
        return {candidates[-1]}
    return set(candidates)


_UNICODE_SUP_MAP = str.maketrans({
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-",
})
_UNICODE_SUP_RE = re.compile(r"[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+")


def _normalize_sci_math_str(s: str) -> str:
    t = normalize_minus_and_commas(s)
    t = t.replace("\x0c", "\\f").replace("\x08", "\\b")
    t = t.replace("\u00d7", " \\times ").replace("\u00b7", " \\times ")
    t = re.sub(r"\\(?:cdot|ast)\b", r" \\times ", t)
    t = _UNICODE_SUP_RE.sub(lambda m: "^{" + m.group(0).translate(_UNICODE_SUP_MAP) + "}", t)
    t = re.sub(r"\\(?:mathrm|text|textrm|textbf|mathit|pu)\{([^{}]*)\}", r" \1 ", t)
    t = t.replace("$", " ")
    # Strip trailing unit exponents attached to unit letters (e.g. mol^{-1}, s^{-2}, m^2, cm^3, m/s^2)
    t = re.sub(r"\b[A-Za-z]+\s*(?:/\s*[A-Za-z]+\s*)*(?:\^\s*\{?\s*[+-]?\d+\s*\}?)+", " ", t)
    return t


def parse_numeric_value(raw_text: str) -> Optional[float]:
    span = extract_answer_span(raw_text)
    search_targets = [span, raw_text[-240:] if raw_text else ""]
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
            # Remove leading LHS assignment like `P = ` inside explicit answer span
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


def grade_item(item: Dict[str, Any], raw_output: str) -> Tuple[bool, str]:
    qtype = item["qtype"]
    if qtype == "mcq_single":
        valid = set(item["valid_letters"])
        pred_set = parse_mcq_letters(raw_output, valid, single_choice=True)
        gold_set = set(item["gold_letters"])
        pred_str = ",".join(sorted(pred_set))
        return (pred_set == gold_set and len(pred_set) == 1), pred_str

    if qtype == "mcq_multi":
        valid = set(item["valid_letters"])
        pred_set = parse_mcq_letters(raw_output, valid, single_choice=False)
        gold_set = set(item["gold_letters"])
        pred_str = ",".join(sorted(pred_set))
        return (pred_set == gold_set and len(gold_set) > 0), pred_str

    if qtype == "numeric":
        gold_val = float(item["gold_number"])
        rel_tol = float(item["rel_tol"])
        abs_tol = float(item["abs_tol"])
        pred_val = parse_numeric_value(raw_output)
        if pred_val is None or (not math.isfinite(pred_val)):
            return False, "NONE"
        if gold_val == 0.0:
            ok = abs(pred_val) <= max(abs_tol, 1e-12)
        else:
            tol = max(rel_tol * abs(gold_val), abs_tol)
            ok = abs(pred_val - gold_val) <= tol
        return ok, f"{pred_val:.8g}"

    span = extract_answer_span(raw_output).strip().lower()
    gold_s = str(item["gold_text"]).strip().lower()
    return (span == gold_s and gold_s != ""), span


def canonicalize_sci_open_candidate(item: Dict[str, Any], cand_span: str) -> str:
    sp = clean_extracted_span(cand_span)
    if not sp:
        return ""
    if item["qtype"] == "numeric":
        val = parse_numeric_value(f"[ANSWER] {sp} [/ANSWER]")
        if val is None or (not math.isfinite(val)):
            return ""
        return f"{val:.6g}"
    return sp.strip().lower()


def sci_open_candidates_conflict(item: Dict[str, Any], y_d: str, y_f: str) -> bool:
    """Zero-leakage candidate-only comparison (never reads grader gold/rel_tol/abs_tol metadata)."""
    if item["qtype"] == "numeric":
        vd = parse_numeric_value(f"[ANSWER] {y_d} [/ANSWER]")
        vf = parse_numeric_value(f"[ANSWER] {y_f} [/ANSWER]")
        if vd is None or not math.isfinite(vd):
            return False
        if vf is None or not math.isfinite(vf):
            return True
        scale = max(abs(vd), abs(vf))
        return abs(vd - vf) > max(5e-3 * scale, 1e-12)
    cd = canonicalize_sci_open_candidate(item, y_d)
    cf = canonicalize_sci_open_candidate(item, y_f)
    return bool(cd) and (cd != cf)


_PROTECTED_GOLD_KEYS = frozenset({"gold_letters", "gold_number", "gold_text", "rel_tol", "abs_tol"})


def strip_gold_fields_for_inference(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strips all gold answers and grading tolerances before passing items into inference/verification."""
    return [{k: v for k, v in it.items() if k not in _PROTECTED_GOLD_KEYS} for it in items]


def verify_self_grading_all4750(items: List[Dict[str, Any]]) -> None:
    """Verify 100% of 4,750 science items pass gold==gold grading and nonzero ChemBench numerics reject 0."""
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
        ok, _ = grade_item(it, f"[ANSWER] {g_str} [/ANSWER]")
        assert ok, f"Self-grading failed on {it['uid']} (qtype={qt}, gold={g_str})"
        if qt == "numeric" and it["benchmark"] == "ChemBench" and float(it["gold_number"]) != 0.0:
            ok_zero, _ = grade_item(it, "[ANSWER] 0 [/ANSWER]")
            assert not ok_zero, f"Zero falsely passed nonzero ChemBench numeric {it['uid']} (gold={it['gold_number']})"


def load_sci4750_manifest(out_dir: str, bundle_dir: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidates_m = [
        os.path.join(out_dir, "full4750_items_manifest.json"),
        os.path.join(bundle_dir, "data", "full4750_items_manifest.json"),
    ]
    candidates_c = [
        os.path.join(out_dir, "pid_calibration16.json"),
        os.path.join(bundle_dir, "data", "pid_calibration16.json"),
    ]
    m_path = next((p for p in candidates_m if os.path.exists(p)), "")
    c_path = next((p for p in candidates_c if os.path.exists(p)), "")
    if not m_path or not c_path:
        raise FileNotFoundError(
            f"Offline manifest missing! Checked {candidates_m} and {candidates_c}."
        )
    with open(m_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        for tkey in ("condition_text", "post_condition_text"):
            if tkey in it and isinstance(it[tkey], str):
                it[tkey] = it[tkey].replace("\x0c", "\\f").replace("\x08", "\\b")
    with open(c_path, "r", encoding="utf-8") as f:
        calib = json.load(f)
    assert len(items) == 4750, f"Expected 4750 items in full4750_items_manifest.json, got {len(items)}"
    assert len(calib) == 16, f"Expected 16 calibration items, got {len(calib)}"
    verify_self_grading_all4750(items)
    return items, calib


# 2. Cross-Architecture Backbone, Softcapping, Multi-EOS & Cache Helpers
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
    user_full = (
        f"Problem Statement:\n{item['condition_text']}\n\n"
        f"{item['post_condition_text']}\n\n"
        f"Instruction:\n{m_inst}\n{item['answer_format_hint']}"
    )
    return render_chat_prompt(tokenizer, user_full)


def sort_items_unified(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        items,
        key=lambda it: (
            0 if it["qtype"] in ("mcq_single", "mcq_multi") else 1,
            len(it["condition_text"]) + len(it["post_condition_text"]),
        ),
    )


def get_true_newline_token_ids(tokenizer: Any) -> Set[int]:
    nl_ids: Set[int] = set()
    for probe_s in ["\n", ".\n", "\n\n", ":\n", ")\n", "]\n", "?\n", "!\n", ";\n"]:
        for tid in tokenizer.encode(probe_s, add_special_tokens=False):
            if "\n" in tokenizer.decode([tid], skip_special_tokens=False):
                nl_ids.add(tid)
    return nl_ids


def build_option_token_groups(tokenizer: Any, valid_letters: List[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for let in valid_letters:
        ids: Set[int] = set()
        for variant in (let, f" {let}"):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        if not ids:
            ids.add(tokenizer.encode(let, add_special_tokens=False)[-1])
        groups[let] = sorted(ids)
    return groups


def build_yes_no_token_groups(tokenizer: Any) -> Tuple[List[int], List[int]]:
    yes_ids: Set[int] = set()
    no_ids: Set[int] = set()
    for v in ("Yes", " Yes", "YES", " YES", "yes", " yes"):
        enc = tokenizer.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            yes_ids.add(enc[0])
    for v in ("No", " No", "NO", " NO", "no", " no"):
        enc = tokenizer.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            no_ids.add(enc[0])
    if not yes_ids:
        yes_ids.add(tokenizer.encode("Yes", add_special_tokens=False)[0])
    if not no_ids:
        no_ids.add(tokenizer.encode("No", add_special_tokens=False)[0])
    return sorted(yes_ids), sorted(no_ids)


def get_language_backbone(model: Any) -> Any:
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        return inner.language_model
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


def get_final_logit_softcapping(model: Any) -> Optional[float]:
    tcfg = get_text_config(model)
    sc = getattr(tcfg, "final_logit_softcapping", None)
    if sc is not None and float(sc) > 0.0:
        return float(sc)
    return None


def apply_logit_softcapping(model: Any, logits: torch.Tensor) -> torch.Tensor:
    sc = get_final_logit_softcapping(model)
    if sc is not None:
        return torch.tanh(logits / sc) * sc
    return logits


def apply_lm_head(model: Any, normed_hidden: torch.Tensor) -> torch.Tensor:
    return apply_logit_softcapping(model, model.lm_head(normed_hidden))


def get_all_eos_token_ids(model: Any, tokenizer: Any) -> Set[int]:
    ids: Set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(get_text_config(model), "eos_token_id", None),
    ):
        if isinstance(src, int) and src >= 0:
            ids.add(int(src))
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int) and x >= 0:
                    ids.add(int(x))
    for tok_str in ("<turn|>", "<eos>", "<|im_end|>", "<|endoftext|>"):
        enc = tokenizer.encode(tok_str, add_special_tokens=False)
        if len(enc) == 1 and int(enc[0]) >= 0:
            ids.add(int(enc[0]))
    return ids


def get_decoder_layers(model: Any) -> Any:
    return get_language_backbone(model).layers


def get_final_norm(model: Any) -> Any:
    return get_language_backbone(model).norm


def get_num_layers(model: Any) -> int:
    return len(get_decoder_layers(model))


def get_cache_from_output(out: Any) -> Any:
    kv = getattr(out, "past_key_values", None)
    if kv is None:
        kv = getattr(out, "cache", None)
    return kv


def has_hybrid_linear_attention(model: Any) -> bool:
    tcfg = get_text_config(model)
    ltypes = getattr(tcfg, "layer_types", None)
    if isinstance(ltypes, (list, tuple)) and any("linear" in str(t) for t in ltypes):
        return True
    return False


def has_sliding_global_interleave(model: Any) -> bool:
    tcfg = get_text_config(model)
    ltypes = getattr(tcfg, "layer_types", None)
    if isinstance(ltypes, (list, tuple)) and any("sliding" in str(t) for t in ltypes) and any("full" in str(t) for t in ltypes):
        return True
    return False


def get_deep_peak_band(num_layers: int, model: Any = None) -> Tuple[List[int], List[float]]:
    if model is not None and has_hybrid_linear_attention(model):
        l_start_1idx = max(1, int(round(0.75 * num_layers)))
        l_end_1idx = min(num_layers - 1, max(l_start_1idx + 1, int(round(0.845 * num_layers))))
        idxs_0 = list(range(l_start_1idx - 1, l_end_1idx))
        if len(idxs_0) > 4:
            step = max(1, (len(idxs_0) - 1) // 3)
            idxs_0 = sorted(set([idxs_0[0], idxs_0[min(len(idxs_0) - 1, step)], idxs_0[min(len(idxs_0) - 1, 2 * step)], idxs_0[-1]]))
        k = len(idxs_0)
        return idxs_0, [1.0 / k for _ in range(k)]

    if model is not None and has_sliding_global_interleave(model):
        # Anchor directly on Gemma-4 global full-attention synthesis milestones in [0.68*L, 0.82*L]
        tcfg = get_text_config(model)
        ltypes = list(getattr(tcfg, "layer_types", []) or [])
        lo_0 = max(0, int(round(0.68 * num_layers)) - 1)
        hi_0 = min(num_layers - 2, max(lo_0 + 1, int(round(0.82 * num_layers)) - 1))
        full_in_band = [i for i in range(lo_0, hi_0 + 1) if i < len(ltypes) and "full" in str(ltypes[i])]
        if len(full_in_band) >= 2:
            f0, f1 = full_in_band[0], full_in_band[-1]
            m1 = f0 + max(1, (f1 - f0) // 3)
            m2 = f0 + max(1, (2 * (f1 - f0)) // 3)
            idxs_0 = sorted(set(i for i in (f0, m1, m2, f1) if 0 <= i < num_layers - 1))
            k = len(idxs_0)
            return idxs_0, [1.0 / k for _ in range(k)]

    l_start_1idx = max(1, int(round(0.69 * num_layers)))
    l_end_1idx = min(num_layers - 1, max(l_start_1idx + 1, int(round(0.78 * num_layers))))
    idxs_0 = list(range(l_start_1idx - 1, l_end_1idx))
    if len(idxs_0) > 4:
        idxs_0 = [idxs_0[0], idxs_0[len(idxs_0) // 3], idxs_0[(2 * len(idxs_0)) // 3], idxs_0[-1]]
        idxs_0 = sorted(set(idxs_0))
    k = len(idxs_0)
    if k == 4:
        weights = [0.40, 0.40, 0.10, 0.10]
    elif k >= 2:
        raw_w = [0.40 if j < 2 else 0.20 / max(1, k - 2) for j in range(k)]
        s = sum(raw_w)
        weights = [w / s for w in raw_w]
    else:
        weights = [1.0]
    return idxs_0, weights


def load_frozen_language_model(model_id: str, dtype: torch.dtype, hf_cache: str, device: torch.device) -> Any:
    cfg = AutoConfig.from_pretrained(model_id, cache_dir=hf_cache)
    archs = getattr(cfg, "architectures", []) or []
    mtype = str(getattr(cfg, "model_type", "") or "").lower()
    is_quantized = hasattr(cfg, "quantization_config") and cfg.quantization_config is not None
    is_multimodal_wrapper = (
        any("ForConditionalGeneration" in a or "ImageTextToText" in a for a in archs)
        or mtype in ("qwen3_5", "qwen3_5_moe", "gemma4", "gemma3")
    )

    loader_cls = AutoModelForCausalLM
    if is_multimodal_wrapper:
        if AutoModelForImageTextToText is not None:
            loader_cls = AutoModelForImageTextToText
        elif AutoModelForMultimodalLM is not None:
            loader_cls = AutoModelForMultimodalLM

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
            used_device_map = False
            try:
                model = loader_cls.from_pretrained(model_id, dtype=dtype, **load_kwargs)
            except TypeError:
                model = loader_cls.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
    except (ValueError, ImportError, ModuleNotFoundError):
        load_kwargs.pop("device_map", None)
        used_device_map = False
        model = loader_cls.from_pretrained(model_id, dtype=dtype, **load_kwargs)

    # Free unused multimodal vision/audio encoders on text-only benchmarks (Qwen3.5 `visual` + Gemma-4 `vision_tower`/`audio_tower`)
    inner = getattr(model, "model", None)
    freed_any = False
    if inner is not None:
        for mm_attr in ("visual", "vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if hasattr(inner, mm_attr) and getattr(inner, mm_attr) is not None:
                setattr(inner, mm_attr, None)
                freed_any = True
    if freed_any:
        gc.collect()
        safe_cuda_empty_cache(device)

    if not is_quantized and not used_device_map:
        model = model.to(device)
    gc.collect()
    model.eval()
    return model


_IMMUTABLE_CACHE_ATTRS = frozenset({
    "config", "_config", "layers", "key_cache", "value_cache",
    "transformer_layers", "layer_types", "is_sliding", "is_compileable",
    "is_croppable", "supports_early_init", "sliding_window", "_sliding_window_tensor",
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


def _clone_state_tree(val: Any) -> Tuple[bool, Any]:
    if val is None or isinstance(val, (int, float, bool)):
        return True, val
    if isinstance(val, torch.Tensor):
        return True, val.clone()
    if isinstance(val, list):
        if not val:
            return True, []
        if all(isinstance(x, str) for x in val):
            return False, None
        sub = []
        any_mutable = False
        for x in val:
            ok, cx = _clone_state_tree(x)
            if not ok:
                return False, None
            if isinstance(x, (torch.Tensor, list, dict)) or x is None:
                any_mutable = True
            sub.append(cx)
        return (True, sub) if any_mutable else (False, None)
    if isinstance(val, dict):
        sub_d = {}
        for k, v in val.items():
            ok, cv = _clone_state_tree(v)
            if not ok:
                return False, None
            sub_d[k] = cv
        return True, sub_d
    return False, None


def _restore_state_tree(cur_val: Any, snap_val: Any) -> Any:
    if snap_val is None or isinstance(snap_val, (int, float, bool)):
        return snap_val
    if isinstance(snap_val, torch.Tensor):
        if (
            isinstance(cur_val, torch.Tensor)
            and cur_val.shape == snap_val.shape
            and cur_val.dtype == snap_val.dtype
            and cur_val.device == snap_val.device
        ):
            cur_val.copy_(snap_val)
            return cur_val
        return snap_val.clone()
    if isinstance(snap_val, list):
        if isinstance(cur_val, list) and len(cur_val) == len(snap_val):
            for idx in range(len(snap_val)):
                cur_val[idx] = _restore_state_tree(cur_val[idx], snap_val[idx])
            return cur_val
        return [_restore_state_tree(None, x) for x in snap_val]
    if isinstance(snap_val, dict):
        if isinstance(cur_val, dict):
            for k in list(cur_val.keys()):
                if k not in snap_val:
                    del cur_val[k]
            for k, sv in snap_val.items():
                cur_val[k] = _restore_state_tree(cur_val.get(k), sv)
            return cur_val
        return {k: _restore_state_tree(None, sv) for k, sv in snap_val.items()}
    return snap_val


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


def crop_kv_cache(past_kv: Any, target_len: int) -> Any:
    if past_kv is None:
        return None
    handled = False
    if hasattr(past_kv, "layers"):
        for layer in past_kv.layers:
            if hasattr(layer, "keys") and isinstance(layer.keys, torch.Tensor) and layer.keys.numel() > 0:
                layer.keys = layer.keys[..., :target_len, :]
                if isinstance(getattr(layer, "values", None), torch.Tensor) and layer.values.numel() > 0:
                    layer.values = layer.values[..., :target_len, :]
        handled = True
    if hasattr(past_kv, "key_cache"):
        for i in range(len(past_kv.key_cache)):
            kc = past_kv.key_cache[i]
            vc = past_kv.value_cache[i]
            if isinstance(kc, torch.Tensor) and kc.numel() > 0:
                past_kv.key_cache[i] = kc[..., :target_len, :]
            if isinstance(vc, torch.Tensor) and vc.numel() > 0:
                past_kv.value_cache[i] = vc[..., :target_len, :]
        if hasattr(past_kv, "_seen_tokens"):
            past_kv._seen_tokens = target_len
        handled = True
    if handled:
        return past_kv
    if isinstance(past_kv, tuple):
        return tuple(
            (
                k[..., :target_len, :] if (isinstance(k, torch.Tensor) and k.numel() > 0) else k,
                v[..., :target_len, :] if (isinstance(v, torch.Tensor) and v.numel() > 0) else v,
            )
            for k, v in past_kv
        )
    raise RuntimeError(f"Unsupported KV cache type for time cropping: {type(past_kv)}")


def snapshot_kv_cache(past_kv: Any, fallback_seq_len: int, model: Any = None, probe_len: int = 16) -> Dict[str, Any]:
    """
    Universal snapshot across Qwen3.5 hybrid (`GatedDeltaNet` + `DynamicLayer`) and
    Gemma-4 sliding-window (`DynamicSlidingWindowLayer` + `DynamicLayer`) caches.
    Sliding-window layers clone their bounded window tensors so probing past `sliding_window`
    never evicts pre-probe keys.
    """
    if past_kv is None:
        return {}
    if isinstance(past_kv, tuple):
        return {
            "is_tuple": True,
            "fallback_seq_len": int(fallback_seq_len),
            "tuple_lens": [int(k.shape[-2]) if (isinstance(k, torch.Tensor) and k.numel() > 0) else None for k, _ in past_kv],
        }

    snap: Dict[str, Any] = {"fallback_seq_len": int(fallback_seq_len)}

    if hasattr(past_kv, "key_cache") and isinstance(past_kv.key_cache, list):
        kc_lens: List[Optional[int]] = []
        for kc in past_kv.key_cache:
            if kc is None:
                kc_lens.append(None)
            elif isinstance(kc, torch.Tensor) and kc.numel() == 0:
                kc_lens.append(0)
            elif isinstance(kc, torch.Tensor) and kc.ndim >= 3:
                kc_lens.append(int(kc.shape[-2]))
            else:
                kc_lens.append(None)
        snap["top_key_cache_lens"] = kc_lens

    top_attrs: Dict[str, Any] = {}
    for attr in _iter_obj_state_keys(past_kv):
        try:
            val = getattr(past_kv, attr)
        except Exception:
            continue
        ok, cloned = _clone_state_tree(val)
        if ok:
            top_attrs[attr] = cloned
    snap["top_attrs"] = top_attrs

    if hasattr(past_kv, "layers") and isinstance(past_kv.layers, (list, tuple)):
        layer_snaps: List[Dict[str, Any]] = []
        for lyr in past_kv.layers:
            entry: Dict[str, Any] = {}
            k_t = getattr(lyr, "keys", None)
            v_t = getattr(lyr, "values", None)
            is_slid = bool(getattr(lyr, "is_sliding", False)) or ("SlidingWindow" in type(lyr).__name__)
            if k_t is None:
                entry["key_state"] = None
            elif isinstance(k_t, torch.Tensor) and k_t.numel() == 0:
                entry["key_state"] = (0, k_t.shape, k_t.dtype, k_t.device)
            elif is_slid and isinstance(k_t, torch.Tensor) and k_t.ndim >= 3:
                sw = int(getattr(lyr, "sliding_window", 0) or 0)
                cur_slid_len = int(k_t.shape[-2])
                if sw > 0 and (cur_slid_len + int(probe_len) <= sw - 1):
                    entry["key_state"] = cur_slid_len
                else:
                    v_cpu = v_t.detach().to("cpu") if (isinstance(v_t, torch.Tensor) and v_t.numel() > 0) else None
                    entry["key_state"] = ("cpu_pair", k_t.detach().to("cpu"), v_cpu, k_t.device, k_t.dtype)
            elif isinstance(k_t, torch.Tensor) and k_t.ndim >= 3:
                entry["key_state"] = int(k_t.shape[-2])

            l_attrs: Dict[str, Any] = {}
            for attr in _iter_obj_state_keys(lyr):
                if attr in ("keys", "values"):
                    continue
                try:
                    val = getattr(lyr, attr)
                except Exception:
                    continue
                ok, cloned = _clone_state_tree(val)
                if ok:
                    l_attrs[attr] = cloned
            entry["attrs"] = l_attrs
            layer_snaps.append(entry)
        snap["layers"] = layer_snaps

    if model is not None:
        rd_map: Dict[str, Any] = {}
        for tag, obj in (("root", model), ("inner", getattr(model, "model", None)), ("lang", get_language_backbone(model))):
            if obj is not None and hasattr(obj, "rope_deltas"):
                rd = getattr(obj, "rope_deltas")
                rd_map[tag] = rd.clone() if isinstance(rd, torch.Tensor) else rd
        if rd_map:
            snap["rope_deltas"] = (model, rd_map)

    return snap


def restore_kv_cache(past_kv: Any, snap: Dict[str, Any]) -> Any:
    if past_kv is None or not snap:
        return past_kv
    if snap.get("is_tuple"):
        return tuple(
            (
                (k[..., :kl, :], v[..., :kl, :]) if (kl is not None and isinstance(k, torch.Tensor) and k.numel() > 0) else (k, v)
            )
            for (k, v), kl in zip(past_kv, snap["tuple_lens"])
        )

    handled = False
    if "top_key_cache_lens" in snap and hasattr(past_kv, "key_cache"):
        for i, kl in enumerate(snap["top_key_cache_lens"]):
            if i >= len(past_kv.key_cache):
                break
            kc = past_kv.key_cache[i]
            vc = past_kv.value_cache[i]
            if kl is None:
                past_kv.key_cache[i] = None
                past_kv.value_cache[i] = None
            elif kl == 0:
                if isinstance(kc, torch.Tensor) and kc.numel() > 0:
                    past_kv.key_cache[i] = kc[..., :0, :]
                    past_kv.value_cache[i] = vc[..., :0, :]
            else:
                if isinstance(kc, torch.Tensor) and kc.numel() > 0:
                    past_kv.key_cache[i] = kc[..., :kl, :]
                if isinstance(vc, torch.Tensor) and vc.numel() > 0:
                    past_kv.value_cache[i] = vc[..., :kl, :]
        handled = True

    if "top_attrs" in snap:
        for attr, sval in snap["top_attrs"].items():
            cur_v = getattr(past_kv, attr, None)
            restored_v = _restore_state_tree(cur_v, sval)
            try:
                setattr(past_kv, attr, restored_v)
            except Exception:
                pass
        handled = True

    if "layers" in snap and hasattr(past_kv, "layers"):
        for lyr, entry in zip(past_kv.layers, snap["layers"]):
            ks = entry.get("key_state", "unset")
            if ks is None:
                lyr.keys = None
                lyr.values = None
            elif isinstance(ks, tuple) and ks[0] == 0:
                _, shp, dt, dev = ks
                lyr.keys = torch.empty(shp, dtype=dt, device=dev)
                lyr.values = torch.empty(shp, dtype=dt, device=dev)
            elif isinstance(ks, tuple) and ks[0] == "cpu_pair":
                _, k_cpu, v_cpu, orig_dev, orig_dt = ks
                lyr.keys = k_cpu.to(device=orig_dev, dtype=orig_dt)
                if v_cpu is not None:
                    lyr.values = v_cpu.to(device=orig_dev, dtype=orig_dt)
            elif isinstance(ks, int):
                if isinstance(getattr(lyr, "keys", None), torch.Tensor) and lyr.keys.numel() > 0:
                    lyr.keys = lyr.keys[..., :ks, :]
                    if isinstance(getattr(lyr, "values", None), torch.Tensor) and lyr.values.numel() > 0:
                        lyr.values = lyr.values[..., :ks, :]
            for attr, sval in entry.get("attrs", {}).items():
                cur_v = getattr(lyr, attr, None)
                restored_v = _restore_state_tree(cur_v, sval)
                try:
                    setattr(lyr, attr, restored_v)
                except Exception:
                    pass
        handled = True

    if "rope_deltas" in snap:
        mdl, rd_map = snap["rope_deltas"]
        for tag, obj in (("root", mdl), ("inner", getattr(mdl, "model", None)), ("lang", get_language_backbone(mdl))):
            if obj is not None and tag in rd_map:
                sv = rd_map[tag]
                setattr(obj, "rope_deltas", sv.clone() if isinstance(sv, torch.Tensor) else sv)

    if handled:
        return past_kv
    return crop_kv_cache(past_kv, int(snap["fallback_seq_len"]))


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


class PeakLayerCatcher:
    def __init__(self, model: Any, peak_layers_0: List[int]) -> None:
        self.model = model
        self.final_norm = get_final_norm(model)
        self.softcap = get_final_logit_softcapping(model)
        self.peak_layers_0 = peak_layers_0
        self.captured: Dict[int, torch.Tensor] = {}
        self.hooks: List[Any] = []
        self.enabled: bool = False
        dec_layers = get_decoder_layers(model)

        for l0 in peak_layers_0:
            def make_hook(lid: int):
                def _fn(_mod: Any, _inp: Any, out: Any) -> None:
                    if not self.enabled:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    self.captured[lid] = h[:, -1, :].detach()
                return _fn
            self.hooks.append(dec_layers[l0].register_forward_hook(make_hook(l0)))

    def _softcap(self, lg: torch.Tensor) -> torch.Tensor:
        if self.softcap is not None:
            return torch.tanh(lg / self.softcap) * self.softcap
        return lg

    def compute_peak_and_out_logprobs(
        self,
        final_last_logits: torch.Tensor,
        row_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        sub_final = final_last_logits.index_select(0, row_indices) if row_indices is not None else final_last_logits
        out_lp = F.log_softmax(sub_final.float(), dim=-1)
        if not self.peak_layers_0:
            return [], out_lp
        h_list = [
            (self.captured[l0].index_select(0, row_indices) if row_indices is not None else self.captured[l0])
            for l0 in self.peak_layers_0
        ]
        h_stack = torch.stack(h_list, dim=0)
        lg_stack = self._softcap(self.model.lm_head(self.final_norm(h_stack)).float())
        peak_lps = [F.log_softmax(lg_stack[k], dim=-1) for k in range(lg_stack.shape[0])]
        return peak_lps, out_lp

    def compute_subvocab_logits(
        self,
        final_last_logits: torch.Tensor,
        cand_ids: List[int],
        row_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cand_t = torch.tensor(cand_ids, dtype=torch.long, device=final_last_logits.device)
        sub_final = final_last_logits.index_select(0, row_indices) if row_indices is not None else final_last_logits
        out_sub = sub_final.index_select(-1, cand_t).float()
        h_list = [
            (self.captured[l0].index_select(0, row_indices) if row_indices is not None else self.captured[l0])
            for l0 in self.peak_layers_0
        ]
        h_norm = self.final_norm(torch.stack(h_list, dim=0))
        w_sub = self.model.lm_head.weight.index_select(0, cand_t)
        peak_sub = torch.matmul(h_norm.float(), w_sub.float().t())
        if getattr(self.model.lm_head, "bias", None) is not None:
            b_sub = self.model.lm_head.bias.index_select(0, cand_t).float()
            peak_sub = peak_sub + b_sub.view(1, 1, -1)
        peak_sub = self._softcap(peak_sub)
        return peak_sub, out_sub

    def compute_yesno_logodds(
        self,
        final_last_logits: torch.Tensor,
        yes_ids: List[int],
        no_ids: List[int],
        peak_weights: List[float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        yn_ids = list(yes_ids) + list(no_ids)
        n_yes = len(yes_ids)
        peak_sub, out_sub = self.compute_subvocab_logits(final_last_logits, yn_ids)
        sf_vec = torch.logsumexp(out_sub[:, :n_yes], dim=-1) - torch.logsumexp(out_sub[:, n_yes:], dim=-1)
        sd_vec = torch.zeros_like(sf_vec)
        for k, w_l in enumerate(peak_weights):
            sl_vec = torch.logsumexp(peak_sub[k, :, :n_yes], dim=-1) - torch.logsumexp(peak_sub[k, :, n_yes:], dim=-1)
            sd_vec = sd_vec + float(w_l) * sl_vec
        return sd_vec, sf_vec

    def close(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.captured.clear()


# =============================================================================
# 3. Probability Partition, Flip-Radius & Adaptive Batching Helpers
# =============================================================================

def option_probs_from_subvocab_batch(
    peak_sub: torch.Tensor,
    out_sub: torch.Tensor,
    cand_pos_map: Dict[int, int],
    items_sub: List[Dict[str, Any]],
    opt_groups_by_uid: Dict[str, Dict[str, List[int]]],
    peak_weights: List[float],
) -> List[Tuple[Dict[str, float], Dict[str, float], float, float]]:
    results: List[Tuple[Dict[str, float], Dict[str, float], float, float]] = []
    K_pk = peak_sub.shape[0]
    for r_i, it in enumerate(items_sub):
        vlets = it["valid_letters"]
        og = opt_groups_by_uid[it["uid"]]
        out_scores = []
        for let in vlets:
            cols = [cand_pos_map[tid] for tid in og[let]]
            val = float(out_sub[r_i, cols[0]].item()) if len(cols) == 1 else float(torch.logsumexp(out_sub[r_i, cols], dim=-1).item())
            out_scores.append(val)
        out_t = torch.tensor(out_scores, dtype=torch.float32)
        p_out_t = F.softmax(out_t, dim=-1)
        m_final = float((torch.topk(out_t, k=2).values[0] - torch.topk(out_t, k=2).values[1]).item()) if len(out_scores) >= 2 else 99.0

        p_deep_acc = torch.zeros(len(vlets), dtype=torch.float32)
        deep_raw_acc = torch.zeros(len(vlets), dtype=torch.float32)
        for k in range(K_pk):
            w = float(peak_weights[k])
            l_scores = []
            for let in vlets:
                cols = [cand_pos_map[tid] for tid in og[let]]
                val = float(peak_sub[k, r_i, cols[0]].item()) if len(cols) == 1 else float(torch.logsumexp(peak_sub[k, r_i, cols], dim=-1).item())
                l_scores.append(val)
            lt = torch.tensor(l_scores, dtype=torch.float32)
            p_deep_acc = p_deep_acc + w * F.softmax(lt, dim=-1)
            deep_raw_acc = deep_raw_acc + w * lt

        m_deep = float((torch.topk(deep_raw_acc, k=2).values[0] - torch.topk(deep_raw_acc, k=2).values[1]).item()) if len(vlets) >= 2 else 99.0
        p_deep = {let: float(p_deep_acc[i].item()) for i, let in enumerate(vlets)}
        p_out = {let: float(p_out_t[i].item()) for i, let in enumerate(vlets)}
        results.append((p_deep, p_out, m_deep, m_final))
    return results


def option_probs_for_row(
    b_idx: int,
    peak_lps: List[torch.Tensor],
    out_lp: torch.Tensor,
    opt_groups: Dict[str, List[int]],
    valid_letters: List[str],
    peak_weights: List[float],
) -> Tuple[Dict[str, float], Dict[str, float], float, float]:
    out_scores = []
    for let in valid_letters:
        idxs = opt_groups[let]
        val = float(out_lp[b_idx, idxs[0]].item()) if len(idxs) == 1 else float(torch.logsumexp(out_lp[b_idx, idxs], dim=-1).item())
        out_scores.append(val)
    out_t = torch.tensor(out_scores, dtype=torch.float32)
    p_out_t = F.softmax(out_t, dim=-1)
    raw_margin_f = float((torch.topk(out_t, k=2).values[0] - torch.topk(out_t, k=2).values[1]).item()) if len(out_scores) >= 2 else 99.0

    p_deep_acc = torch.zeros(len(valid_letters), dtype=torch.float32)
    deep_raw_acc = torch.zeros(len(valid_letters), dtype=torch.float32)
    for lp_l, w in zip(peak_lps, peak_weights):
        l_scores = []
        for let in valid_letters:
            idxs = opt_groups[let]
            val = float(lp_l[b_idx, idxs[0]].item()) if len(idxs) == 1 else float(torch.logsumexp(lp_l[b_idx, idxs], dim=-1).item())
            l_scores.append(val)
        lt = torch.tensor(l_scores, dtype=torch.float32)
        p_deep_acc = p_deep_acc + w * F.softmax(lt, dim=-1)
        deep_raw_acc = deep_raw_acc + w * lt

    raw_margin_deep = float((torch.topk(deep_raw_acc, k=2).values[0] - torch.topk(deep_raw_acc, k=2).values[1]).item()) if len(valid_letters) >= 2 else 99.0
    p_deep = {let: float(p_deep_acc[i].item()) for i, let in enumerate(valid_letters)}
    p_out = {let: float(p_out_t[i].item()) for i, let in enumerate(valid_letters)}
    return p_deep, p_out, raw_margin_deep, raw_margin_f


def full_vocab_partition_for_row(
    b_idx: int,
    peak_lps: List[torch.Tensor],
    out_lp: torch.Tensor,
    opt_groups: Dict[str, List[int]],
    valid_letters: List[str],
    peak_weights: List[float],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    p_out_full: Dict[str, float] = {}
    for let in valid_letters:
        idxs = opt_groups[let]
        lp = float(out_lp[b_idx, idxs[0]].item()) if len(idxs) == 1 else float(torch.logsumexp(out_lp[b_idx, idxs], dim=-1).item())
        p_out_full[let] = math.exp(max(-60.0, min(0.0, lp)))
    s_out = sum(p_out_full.values())
    if s_out >= 1.0:
        p_out_full = {k: v / s_out for k, v in p_out_full.items()}
        p_out_full["__OTHER__"] = 0.0
    else:
        p_out_full["__OTHER__"] = max(0.0, 1.0 - s_out)

    p_deep_full: Dict[str, float] = {let: 0.0 for let in valid_letters}
    p_deep_full["__OTHER__"] = 0.0
    for lp_l, w in zip(peak_lps, peak_weights):
        pl: Dict[str, float] = {}
        for let in valid_letters:
            idxs = opt_groups[let]
            lp = float(lp_l[b_idx, idxs[0]].item()) if len(idxs) == 1 else float(torch.logsumexp(lp_l[b_idx, idxs], dim=-1).item())
            pl[let] = math.exp(max(-60.0, min(0.0, lp)))
        s_l = sum(pl.values())
        wf = float(w)
        if s_l >= 1.0:
            for k in valid_letters:
                p_deep_full[k] += wf * (pl[k] / s_l)
        else:
            for k in valid_letters:
                p_deep_full[k] += wf * pl[k]
            p_deep_full["__OTHER__"] += wf * max(0.0, 1.0 - s_l)
    return p_deep_full, p_out_full


def is_peak_band_unanimous(
    b_idx: int,
    peak_lps: List[torch.Tensor],
    opt_groups: Dict[str, List[int]],
    valid_letters: List[str],
) -> bool:
    if not peak_lps or not valid_letters:
        return False
    tops: Set[str] = set()
    for lp_l in peak_lps:
        best_let = max(
            valid_letters,
            key=lambda let: (
                float(lp_l[b_idx, opt_groups[let][0]].item())
                if len(opt_groups[let]) == 1
                else float(torch.logsumexp(lp_l[b_idx, opt_groups[let]], dim=-1).item())
            ),
        )
        tops.add(best_let)
    return len(tops) == 1


def decision_flip_radius_star(probs: Dict[str, float], coalition_mode: bool = False) -> float:
    if len(probs) < 2:
        return 0.0
    vals = sorted((max(0.0, float(x)) for x in probs.values()), reverse=True)
    tot = sum(vals)
    if tot <= 0.0:
        return 0.0
    vals = [x / tot for x in vals]
    u = vals[0]
    if u <= 0.5:
        return 0.0
    v = max(0.0, 1.0 - u) if coalition_mode else vals[1]
    if u <= v:
        return 0.0
    diff_sq = (math.sqrt(u) - math.sqrt(v)) ** 2
    z = max(1e-15, 1.0 - diff_sq)
    return float(-math.log(z))


def kl_to_consensus(v_probs: Dict[str, float], a_probs: Dict[str, float]) -> float:
    acc = 0.0
    for k, pv in v_probs.items():
        xv = float(pv)
        if xv <= 0.0:
            continue
        xa = float(a_probs.get(k, 0.0))
        if xa <= 0.0:
            return float("inf")
        acc += xv * math.log(xv / max(xa, 1e-15))
    return max(0.0, float(acc))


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
    gen_budget: int = 384,
) -> List[List[Dict[str, Any]]]:
    if not sorted_items:
        return []
    if device.type != "cuda" or base_bs <= 8:
        return [sorted_items[i : i + base_bs] for i in range(0, len(sorted_items), base_bs)]

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    param_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 ** 3)
    free_budget_gb = max(4.0, total_vram_gb - param_gb - 4.5)
    # Conservative KV + activation token budget (~950 tokens per GiB free VRAM covers 60-layer Gemma-4 0.86 MiB/tok)
    max_batch_toks = int(max(4096.0, free_budget_gb * 950.0))

    chunks: List[List[Dict[str, Any]]] = []
    idx = 0
    n = len(sorted_items)
    while idx < n:
        hi = min(n, idx + base_bs)
        max_chars = max(len(it["condition_text"]) + len(it["post_condition_text"]) for it in sorted_items[idx:hi])
        is_mcq_slice = any(it["qtype"] in ("mcq_single", "mcq_multi") for it in sorted_items[idx:hi])
        est_gen = int(0.75 * gen_budget) if is_mcq_slice else min(int(0.45 * gen_budget), 170)
        est_toks = int(max_chars / 3.2) + 110 + est_gen
        allowed_bs = max(4, min(base_bs, max_batch_toks // max(160, est_toks)))
        end_idx = min(n, idx + allowed_bs)
        chunks.append(sorted_items[idx:end_idx])
        idx = end_idx
    return chunks


# =============================================================================
# 4. Cross-Architecture Preflight Invariance Self-Test (Qwen3.5 + Gemma-4)
# =============================================================================

@torch.no_grad()
def run_all_gpu_preflights(model: Any, tokenizer: Any, device: torch.device) -> Dict[str, Any]:
    p_a = render_chat_prompt(tokenizer, "Solve 2 + 2.")
    p_b = render_chat_prompt(tokenizer, "Explain why water is polar in chemistry. Reason step by step concisely.")
    enc = tokenizer([p_a, p_b], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    am = enc["attention_mask"]
    pids = (am.long().cumsum(-1) - 1).clamp_min(0)

    # (1) Hybrid / Sliding-Window KV snapshot & restore invariance
    out1 = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pids, use_cache=True, logits_to_keep=1)
    kv1 = get_cache_from_output(out1)
    s0 = int(am.shape[1])
    snap0 = snapshot_kv_cache(kv1, s0, model=model)
    nt = torch.argmax(out1.logits[:, -1, :], dim=-1, keepdim=True)
    am_n = torch.cat([am, torch.ones((2, 1), dtype=am.dtype, device=device)], dim=1)
    pos_n = pids[:, -1:] + 1

    cue_toks = tokenizer.encode("\nFinal Answer: [ANSWER]", add_special_tokens=False)[:3]
    if len(cue_toks) < 3:
        cue_toks = (cue_toks + [10, 11, 12])[:3]
    cue = torch.tensor([cue_toks], dtype=torch.long, device=device).expand(2, len(cue_toks))
    out_probe = model(
        input_ids=cue,
        attention_mask=torch.cat([am, torch.ones((2, cue.shape[1]), dtype=am.dtype, device=device)], dim=1),
        position_ids=pos_n + torch.arange(cue.shape[1], device=device).unsqueeze(0),
        past_key_values=kv1,
        use_cache=True,
        logits_to_keep=1,
    )
    kv_restored = restore_kv_cache(get_cache_from_output(out_probe), snap0)
    lg_after_restore = model(input_ids=nt, attention_mask=am_n, position_ids=pos_n, past_key_values=kv_restored, use_cache=True).logits[:, -1, :]

    out_ref = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pids, use_cache=True, logits_to_keep=1)
    out_ref_step = model(input_ids=nt, attention_mask=am_n, position_ids=pos_n, past_key_values=get_cache_from_output(out_ref), use_cache=True)
    lg_ref = out_ref_step.logits[:, -1, :]
    diff_restore = float((lg_after_restore.float() - lg_ref.float()).abs().max().item())
    cos_restore = float(F.cosine_similarity(lg_after_restore.float(), lg_ref.float(), dim=-1).min().item())
    assert cos_restore > 0.998 and diff_restore < 1.5, (
        f"KV snapshot/restore invariance failed: diff={diff_restore}, cos={cos_restore} (cache={type(kv1)})"
    )

    # (2) Active-row batch compaction invariance + scaled `inputs_embeds` compatibility
    nt2 = torch.argmax(lg_ref, dim=-1, keepdim=True)
    am_n2 = torch.cat([am_n, torch.ones((2, 1), dtype=am.dtype, device=device)], dim=1)
    pos_n2 = pos_n + 1
    out_uncompacted = model(input_ids=nt2, attention_mask=am_n2, position_ids=pos_n2, past_key_values=get_cache_from_output(out_ref_step), use_cache=False)
    lg_row1_ref = out_uncompacted.logits[1:2, -1, :]

    out_ref_b = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pids, use_cache=True, logits_to_keep=1)
    out_ref_step_b = model(input_ids=nt, attention_mask=am_n, position_ids=pos_n, past_key_values=get_cache_from_output(out_ref_b), use_cache=True)
    keep_row1 = torch.tensor([1], dtype=torch.long, device=device)
    kv_row1 = compact_kv_cache_rows(get_cache_from_output(out_ref_step_b), keep_row1)
    am_r1 = torch.cat([am_n.index_select(0, keep_row1), torch.ones((1, 1), dtype=am.dtype, device=device)], dim=1)
    pos_r1 = pos_n.index_select(0, keep_row1) + 1
    out_compacted = model(input_ids=nt2[1:2], attention_mask=am_r1, position_ids=pos_r1, past_key_values=kv_row1, use_cache=True)
    comp_lg = out_compacted.logits[:, -1, :].float()
    ref_lg = lg_row1_ref.float()
    topk_c = min(64, ref_lg.shape[-1])
    ref_top_idx = ref_lg.topk(topk_c, dim=-1).indices
    diff_compact = float((comp_lg.gather(-1, ref_top_idx) - ref_lg.gather(-1, ref_top_idx)).abs().max().item())
    cos_compact = float(F.cosine_similarity(comp_lg, ref_lg, dim=-1).min().item())
    top1_gap = float((ref_lg.max(dim=-1).values - ref_lg.gather(-1, comp_lg.argmax(dim=-1, keepdim=True)).squeeze(-1)).abs().max().item())
    assert cos_compact > 0.995 and diff_compact < 4.0 and top1_gap < 1.5, (
        f"Row-compaction invariance failed: top64_diff={diff_compact}, cos={cos_compact}, top1_gap={top1_gap}"
    )

    embed_mod = model.get_input_embeddings()
    e_tok = embed_mod(nt2[1:2])
    am_r2 = torch.cat([am_r1, torch.ones((1, 1), dtype=am.dtype, device=device)], dim=1)
    out_emb = model(inputs_embeds=e_tok, attention_mask=am_r2, position_ids=pos_r1 + 1, past_key_values=get_cache_from_output(out_compacted), use_cache=True)
    out_ids_chk = model(
        input_ids=nt2[1:2],
        attention_mask=am_r1,
        position_ids=pos_r1,
        past_key_values=compact_kv_cache_rows(
            get_cache_from_output(
                model(
                    input_ids=nt,
                    attention_mask=am_n,
                    position_ids=pos_n,
                    past_key_values=get_cache_from_output(
                        model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pids, use_cache=True, logits_to_keep=1)
                    ),
                    use_cache=True,
                )
            ),
            keep_row1,
        ),
        use_cache=True,
    )
    out_ids_next = model(input_ids=nt2[1:2], attention_mask=am_r2, position_ids=pos_r1 + 1, past_key_values=get_cache_from_output(out_ids_chk), use_cache=False)
    emb_vs_ids_cos = float(F.cosine_similarity(out_emb.logits[:, -1, :].float(), out_ids_next.logits[:, -1, :].float(), dim=-1).min().item())
    assert emb_vs_ids_cos > 0.998, f"Scaled inputs_embeds vs input_ids mismatch (Gemma embed_scale check): cos={emb_vs_ids_cos}"

    # (3) Softcap-aware Fused Multi-Layer GEMM, Final-Layer Readout Identity & Sub-Vocab O(|C|) Exact Equivalence
    n_l = get_num_layers(model)
    pk_l0, pk_w = get_deep_peak_band(n_l, model=model)
    test_catcher = PeakLayerCatcher(model, pk_l0)
    last_h_box: Dict[str, torch.Tensor] = {}
    last_h_hook = get_decoder_layers(model)[-1].register_forward_hook(
        lambda _m, _i, o: last_h_box.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach())
    )
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    try:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        test_catcher.enabled = True
        out_eq = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pids, use_cache=False, logits_to_keep=1)
        lg_eq = out_eq.logits[:, -1, :]
        fn_mod = get_final_norm(model)
        lg_eq_f = lg_eq.float()
        lg_last_manual = apply_logit_softcapping(model, model.lm_head(fn_mod(last_h_box["h"])).float())
        topk_h = min(64, lg_eq_f.shape[-1])
        eq_top_idx = lg_eq_f.topk(topk_h, dim=-1).indices
        last_head_diff = float((lg_last_manual.gather(-1, eq_top_idx) - lg_eq_f.gather(-1, eq_top_idx)).abs().max().item())
        last_head_cos = float(F.cosine_similarity(lg_last_manual, lg_eq_f, dim=-1).min().item())
        assert last_head_cos > 0.999 and last_head_diff < 1.0, (
            f"Final-layer lm_head/softcap projection mismatch vs model.forward logits: top64_diff={last_head_diff}, cos={last_head_cos}"
        )
        ref_out_lp = F.log_softmax(lg_eq_f, dim=-1)
        ref_pk_lps = [F.log_softmax(apply_logit_softcapping(model, model.lm_head(fn_mod(test_catcher.captured[l0])).float()), dim=-1) for l0 in pk_l0]
        fast_pk_lps, _ = test_catcher.compute_peak_and_out_logprobs(lg_eq)
        fused_top_diffs = []
        for a, b in zip(ref_pk_lps, fast_pk_lps):
            t_idx = a.topk(min(32, a.shape[-1]), dim=-1).indices
            fused_top_diffs.append(float((a.gather(-1, t_idx) - b.gather(-1, t_idx)).abs().max().item()))
        fused_diff = max(fused_top_diffs)
        fused_cos = min(float(F.cosine_similarity(a, b, dim=-1).min().item()) for a, b in zip(ref_pk_lps, fast_pk_lps))
        assert fused_cos > 0.998 and fused_diff < 0.65, f"Fused GEMM mismatch: top32_lp_diff={fused_diff}, cos={fused_cos}"

        def _fp32_full_lp_from_normed(h_f: torch.Tensor) -> torch.Tensor:
            w_all = model.lm_head.weight
            b_all = getattr(model.lm_head, "bias", None)
            parts = []
            for vs in range(0, w_all.shape[0], 32768):
                ve = min(vs + 32768, w_all.shape[0])
                bsl = b_all[vs:ve].float() if b_all is not None else None
                parts.append(F.linear(h_f, w_all[vs:ve].float(), bsl))
            full_lg = apply_logit_softcapping(model, torch.cat(parts, dim=-1))
            return F.log_softmax(full_lg, dim=-1)

        h_norm_all_f32 = fn_mod(torch.stack([test_catcher.captured[l0] for l0 in pk_l0], dim=0)).float()
        fp32_pk_lps = [_fp32_full_lp_from_normed(h_norm_all_f32[k]) for k in range(len(pk_l0))]

        og_test = build_option_token_groups(tokenizer, ["A", "B", "C", "D"])
        fake_items = [{"uid": "t0", "valid_letters": ["A", "B", "C", "D"]}, {"uid": "t1", "valid_letters": ["A", "B", "C", "D"]}]
        og_map = {"t0": og_test, "t1": og_test}
        cand_ids = sorted({tid for ids in og_test.values() for tid in ids})
        cand_pos = {tid: idx for idx, tid in enumerate(cand_ids)}
        pk_sub, out_sub = test_catcher.compute_subvocab_logits(lg_eq, cand_ids)
        fast_opts = option_probs_from_subvocab_batch(pk_sub, out_sub, cand_pos, fake_items, og_map, pk_w)
        for bi in range(2):
            pd_ref, po_ref, md_ref, mf_ref = option_probs_for_row(bi, fp32_pk_lps, ref_out_lp, og_test, ["A", "B", "C", "D"], pk_w)
            pd_fast, po_fast, md_fast, mf_fast = fast_opts[bi]
            for let in ("A", "B", "C", "D"):
                assert abs(pd_ref[let] - pd_fast[let]) < 3e-2 and abs(po_ref[let] - po_fast[let]) < 5e-3
            assert abs(md_ref - md_fast) < 0.12 and abs(mf_ref - mf_fast) < 2e-2

        y_ids, n_ids = build_yes_no_token_groups(tokenizer)
        sd_fast, sf_fast = test_catcher.compute_yesno_logodds(lg_eq, y_ids, n_ids, pk_w)
        sf_ref = torch.logsumexp(ref_out_lp[:, y_ids], dim=-1) - torch.logsumexp(ref_out_lp[:, n_ids], dim=-1)
        sd_ref = sum(float(w) * (torch.logsumexp(lp[:, y_ids], dim=-1) - torch.logsumexp(lp[:, n_ids], dim=-1)) for lp, w in zip(fp32_pk_lps, pk_w))
        assert float((sf_fast - sf_ref).abs().max().item()) < 2e-2
        assert float((sd_fast - sd_ref).abs().max().item()) < 0.12
        del out_eq, h_norm_all_f32, fp32_pk_lps
    finally:
        last_h_hook.remove()
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        test_catcher.close()

    sample_toks = tokenizer.encode("Step 1: check hop 1.\n" * 10 + "Final Answer: [ANSWER] Kabul [/ANSWER]", add_special_tokens=False)
    apos = [-1]
    hit_fast = None
    for k_i in range(1, len(sample_toks) + 1):
        sub_s = sample_toks[:k_i]
        if k_i % 16 == 0 or k_i == len(sample_toks) or "]" in tokenizer.decode([sample_toks[k_i - 1]]):
            hit_fast = check_stop_tag_window(sub_s, apos, 0, tokenizer)
            if hit_fast:
                break
    assert hit_fast == "natural_answer_tag", f"Window stop detector test failed: {hit_fast}"

    del enc, out1, out_probe, out_ref, out_ref_step, out_uncompacted, out_ref_b, out_ref_step_b, out_compacted, out_emb
    safe_cuda_empty_cache(device)
    report = {
        "diff_restore": diff_restore,
        "cos_restore": cos_restore,
        "diff_compact": diff_compact,
        "cos_compact": cos_compact,
        "emb_vs_ids_cos": emb_vs_ids_cos,
        "softcap": get_final_logit_softcapping(model),
        "eos_ids": sorted(get_all_eos_token_ids(model, tokenizer)),
    }
    print(
        f"[PREFLIGHT] Restore diff={diff_restore:.2e} (cos={cos_restore:.6f}) | "
        f"Row-compact diff={diff_compact:.2e} (cos={cos_compact:.6f}) | "
        f"ScaledEmbed cos={emb_vs_ids_cos:.6f} | Softcap={report['softcap']} | EOS={report['eos_ids']} | OK.",
        flush=True,
    )
    return report


# =============================================================================
# 5. PID Calibration, Short-Answer Readout & Cross-Layer Conflict Arbiters
# =============================================================================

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
            f"Problem Statement:\n{c['question']}\n\n{c['options']}\n\nInstruction:\nCarefully verify every intermediate fact and logical condition step by step before concluding.",
        ))
        neg_prompts.append(render_chat_prompt(
            tokenizer,
            f"Problem Statement:\n{c['question']}\n\n{c['options']}\n\nInstruction:\nMake an immediate superficial guess based on surface keywords without checking intermediate facts or conditions.",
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
    diff_mean = (h_pos_unit - h_neg_unit).mean(dim=0)
    if float(diff_mean.norm().item()) < 1e-8:
        u_hat = torch.zeros_like(diff_mean)
        u_hat[0] = 1.0
    else:
        u_hat = F.normalize(diff_mean, dim=0)
    r_star_cos = float((h_pos_unit @ u_hat).mean().item())
    return u_hat, r_star_cos


def strip_answer_tag_from_draft(raw_text: str) -> str:
    s = raw_text
    m = re.search(r"\[ANSWER(?:\]|\b|$)", s, flags=re.IGNORECASE)
    if m:
        s = s[: m.start()]
    s = re.sub(r"(?:\s*(?:So\s+the\s+final\s+answer\s+is|Final\s+Answer)\s*:\s*)+$", "", s, flags=re.IGNORECASE)
    return s.strip()


def extract_option_text_map(post_condition_text: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    clean_post = post_condition_text.replace("\x0c", "\\f").replace("\x08", "\\b").replace("\r\n", "\n")
    for line in clean_post.split("\n"):
        m = re.match(r"^\s*([A-Z])\.\s*(.+)$", line.strip())
        if m:
            mapping[m.group(1)] = m.group(2).strip()
    return mapping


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


def needs_short_answer_finalization(it: Dict[str, Any], raw_draft: str, halt_reason: str) -> bool:
    qt = it["qtype"]
    up = raw_draft.upper()
    has_tag = "[ANSWER]" in up
    if halt_reason.startswith("early_halt_") or halt_reason == "shortcut_halt":
        if qt == "mcq_single":
            return not has_tag
        return "[/ANSWER]" not in up
    if qt == "mcq_single":
        if has_tag:
            return len(parse_mcq_letters(raw_draft, set(it["valid_letters"]), single_choice=True)) == 0
        return True
    if qt == "mcq_multi":
        if has_tag and ("[/ANSWER]" in up or "\n" in raw_draft[up.rfind("[ANSWER]") + 8 :].strip()):
            return len(parse_mcq_letters(raw_draft, set(it["valid_letters"]), single_choice=False)) == 0
        return not has_closed_answer_tag(raw_draft)
    if qt == "numeric":
        if has_tag:
            return parse_numeric_value(raw_draft) is None
        return True
    if not has_closed_or_line_tag(raw_draft):
        return True
    return extract_answer_span(raw_draft) == ""


@torch.no_grad()
def decode_short_answer_batch(
    model: Any,
    tokenizer: Any,
    catcher: PeakLayerCatcher,
    prefixes: List[str],
    peak_weights: List[float],
    use_deep_peak: bool,
    alpha_deep: float,
    device: torch.device,
    max_ans_tokens: int = 16,
    batch_size: int = 24,
    prob_space: bool = False,
) -> Tuple[List[str], List[int]]:
    if not prefixes:
        return [], []

    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    s_pref = [prefixes[i] for i in order]
    eos_ids = get_all_eos_token_ids(model, tokenizer)
    out_txts_ord: List[str] = []
    out_lens_ord: List[int] = []
    prev_en = catcher.enabled
    catcher.enabled = use_deep_peak

    eff_s2_bs = max(1, min(int(batch_size), 16))
    pending_s2 = [s_pref[st : st + eff_s2_bs] for st in range(0, len(s_pref), eff_s2_bs)]
    try:
        while pending_s2:
            chunk = pending_s2.pop(0)
            B = len(chunk)
            try:
                enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                amask = enc["attention_mask"]
                pids = (amask.long().cumsum(-1) - 1).clamp_min(0)
                out = model(input_ids=enc["input_ids"], attention_mask=amask, position_ids=pids, use_cache=True, logits_to_keep=1)
                past_kv = get_cache_from_output(out)

                def _step_pick(last_lg: torch.Tensor) -> torch.Tensor:
                    if (not use_deep_peak) or alpha_deep <= 0.0:
                        return torch.argmax(last_lg, dim=-1)
                    pk_lps, out_lp = catcher.compute_peak_and_out_logprobs(last_lg)
                    catcher.captured.clear()
                    if prob_space:
                        deep_p = torch.zeros_like(out_lp)
                        for lp_l, w in zip(pk_lps, peak_weights):
                            deep_p = deep_p + float(w) * lp_l.exp()
                        if alpha_deep >= 1.0:
                            return torch.argmax(deep_p, dim=-1)
                        return torch.argmax((1.0 - alpha_deep) * out_lp.exp() + alpha_deep * deep_p, dim=-1)
                    deep_lp = torch.zeros_like(out_lp)
                    for lp_l, w in zip(pk_lps, peak_weights):
                        deep_lp = deep_lp + float(w) * lp_l
                    return torch.argmax((1.0 - alpha_deep) * out_lp + alpha_deep * deep_lp, dim=-1)

                nt = _step_pick(out.logits[:, -1, :])
                del out
                gen_toks: List[List[int]] = [[] for _ in range(B)]
                done = [False] * B
                cur_pos = pids[:, -1:] + 1

                for step in range(max_ans_tokens):
                    for b in range(B):
                        if not done[b]:
                            tid = int(nt[b].item())
                            if tid in eos_ids:
                                done[b] = True
                                continue
                            gen_toks[b].append(tid)
                            s_cur = tokenizer.decode(gen_toks[b], skip_special_tokens=True)
                            if "[/ANSWER]" in s_cur.upper() or ("\n" in s_cur.strip() and len(s_cur.strip()) > 0):
                                done[b] = True
                    if all(done) or step == max_ans_tokens - 1:
                        break
                    amask = torch.cat([amask, torch.ones((B, 1), dtype=amask.dtype, device=device)], dim=1)
                    out = model(input_ids=nt.unsqueeze(1), attention_mask=amask, position_ids=cur_pos, past_key_values=past_kv, use_cache=True)
                    past_kv = get_cache_from_output(out)
                    nt = _step_pick(out.logits[:, -1, :])
                    cur_pos = cur_pos + 1
                    del out

                del past_kv, enc, amask, pids
                for b in range(B):
                    out_txts_ord.append(tokenizer.decode(gen_toks[b], skip_special_tokens=True).strip())
                    out_lens_ord.append(len(gen_toks[b]))
            except torch.cuda.OutOfMemoryError:
                catcher.captured.clear()
                gc.collect()
                safe_cuda_empty_cache(device)
                if B <= 1:
                    raise
                mid_b = B // 2
                pending_s2 = [chunk[:mid_b], chunk[mid_b:]] + pending_s2
                continue
    finally:
        catcher.captured.clear()
        catcher.enabled = prev_en

    out_txts = [""] * len(prefixes)
    out_lens = [0] * len(prefixes)
    for rank_i, orig_i in enumerate(order):
        out_txts[orig_i] = out_txts_ord[rank_i]
        out_lens[orig_i] = out_lens_ord[rank_i]
    return out_txts, out_lens


@torch.no_grad()
def verify_conflict_options_cross_layer(
    model: Any,
    tokenizer: Any,
    catcher: PeakLayerCatcher,
    peak_weights: List[float],
    conflict_entries: List[Tuple[str, Dict[str, Any], str]],
    yes_ids: List[int],
    no_ids: List[int],
    device: torch.device,
    batch_size: int = 24,
) -> Tuple[Dict[str, Optional[str]], Dict[str, int]]:
    if not conflict_entries:
        return {}, {}

    prompts: List[str] = []
    keys: List[Tuple[str, str]] = []
    vlets_by_uid: Dict[str, List[str]] = {}
    probe_cnt: Dict[str, int] = {}

    for uid, it, body_d in conflict_entries:
        vlets = list(it["valid_letters"])
        vlets_by_uid[uid] = vlets
        probe_cnt[uid] = len(vlets)
        opt_map = extract_option_text_map(it["post_condition_text"])
        trimmed_body = body_d[-1200:] if len(body_d) > 1200 else body_d
        analysis_blk = f"Analysis:\n{trimmed_body}\n\n" if trimmed_body.strip() else ""
        for let in vlets:
            opt_txt = opt_map.get(let, let)
            prompts.append(render_chat_prompt(
                tokenizer,
                f"Problem Statement:\n{it['condition_text']}\n\n{it['post_condition_text']}\n\n"
                f"{analysis_blk}Candidate Verification:\n"
                f"Consider Option {let} individually: \"{let}. {opt_txt}\"\n"
                f"Based strictly on the Problem Statement and reasoning above, is Option {let} the correct answer? "
                f"Respond immediately with Yes or No.",
            ))
            keys.append((uid, let))

    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    s_prompts = [prompts[idx] for idx in order]
    s_keys = [keys[idx] for idx in order]

    eff_v_bs = max(1, min(int(batch_size), 16))
    pending_v = [
        (s_prompts[st : st + eff_v_bs], s_keys[st : st + eff_v_bs])
        for st in range(0, len(s_prompts), eff_v_bs)
    ]
    score_d: Dict[Tuple[str, str], float] = {}
    score_f: Dict[Tuple[str, str], float] = {}
    prev_en = catcher.enabled
    catcher.enabled = True
    try:
        while pending_v:
            cp, ck = pending_v.pop(0)
            try:
                enc = tokenizer(cp, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
                out = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    position_ids=pos,
                    use_cache=False,
                    logits_to_keep=1,
                )
                sd_vec, sf_vec = catcher.compute_yesno_logodds(out.logits[:, -1, :], yes_ids, no_ids, peak_weights)
                catcher.captured.clear()

                for j, k_pair in enumerate(ck):
                    score_d[k_pair] = float(sd_vec[j].item())
                    score_f[k_pair] = float(sf_vec[j].item())
                del out, enc, pos
            except torch.cuda.OutOfMemoryError:
                catcher.captured.clear()
                gc.collect()
                safe_cuda_empty_cache(device)
                if len(cp) <= 1:
                    raise
                mid_b = len(cp) // 2
                pending_v = [(cp[:mid_b], ck[:mid_b]), (cp[mid_b:], ck[mid_b:])] + pending_v
                continue
    finally:
        catcher.captured.clear()
        catcher.enabled = prev_en

    winners: Dict[str, Optional[str]] = {}
    for uid, vlets in vlets_by_uid.items():
        if len(vlets) < 2:
            winners[uid] = vlets[0] if vlets else None
            continue
        best_let: Optional[str] = None
        best_c = 0.0
        for let in vlets:
            other_d = max(score_d[(uid, j)] for j in vlets if j != let)
            other_f = max(score_f[(uid, j)] for j in vlets if j != let)
            c_let = min(score_d[(uid, let)] - other_d, score_f[(uid, let)] - other_f)
            if c_let > best_c:
                best_c = c_let
                best_let = let
        winners[uid] = best_let if best_c > 0.0 else None
    return winners, probe_cnt


@torch.no_grad()
def verify_open_candidates_cross_layer(
    model: Any,
    tokenizer: Any,
    catcher: PeakLayerCatcher,
    peak_weights: List[float],
    open_conflicts: List[Tuple[str, Dict[str, Any], str, List[Tuple[str, str]]]],
    yes_ids: List[int],
    no_ids: List[int],
    device: torch.device,
    batch_size: int = 24,
) -> Tuple[Dict[str, Optional[str]], Dict[str, int]]:
    """
    Parameter-Free Cross-Layer Conflict Arbiter for Open-Ended Two-Hop Compositional QA:
        C(y) = min_{r in {D, F}} [s_r(y) - max_{y' != y} s_r(y')] > 0
    Returns winner iff BOTH mid-deep and final layers unanimously affirm candidate y over rival y'.
    """
    if not open_conflicts:
        return {}, {}

    prompts: List[str] = []
    keys: List[Tuple[str, str]] = []
    tags_by_uid: Dict[str, List[str]] = {}
    probe_cnt: Dict[str, int] = {}

    for uid, it, body_d, cand_list in open_conflicts:
        tags = [tg for tg, _ in cand_list]
        tags_by_uid[uid] = tags
        probe_cnt[uid] = len(cand_list)
        trimmed_body = body_d[-1000:] if len(body_d) > 1000 else body_d
        analysis_blk = f"Analysis:\n{trimmed_body}\n\n" if trimmed_body.strip() else ""
        post_blk = f"\n\n{it['post_condition_text']}" if it.get("post_condition_text", "").strip() else ""
        for tg, cand_str in cand_list:
            prompts.append(render_chat_prompt(
                tokenizer,
                f"Problem Statement:\n{it['condition_text']}{post_blk}\n\n"
                f"{analysis_blk}Candidate Verification:\n"
                f"Consider the proposed final answer: \"{cand_str}\"\n"
                f"Based strictly on the Problem Statement and verified facts in the reasoning above, "
                f"is \"{cand_str}\" the correct final answer? Respond immediately with Yes or No.",
            ))
            keys.append((uid, tg))

    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    s_prompts = [prompts[idx] for idx in order]
    s_keys = [keys[idx] for idx in order]

    eff_v_bs = max(1, min(int(batch_size), 16))
    pending_v = [
        (s_prompts[st : st + eff_v_bs], s_keys[st : st + eff_v_bs])
        for st in range(0, len(s_prompts), eff_v_bs)
    ]
    score_d: Dict[Tuple[str, str], float] = {}
    score_f: Dict[Tuple[str, str], float] = {}
    prev_en = catcher.enabled
    catcher.enabled = True
    try:
        while pending_v:
            cp, ck = pending_v.pop(0)
            try:
                enc = tokenizer(cp, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
                out = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    position_ids=pos,
                    use_cache=False,
                    logits_to_keep=1,
                )
                sd_vec, sf_vec = catcher.compute_yesno_logodds(out.logits[:, -1, :], yes_ids, no_ids, peak_weights)
                catcher.captured.clear()

                for j, k_pair in enumerate(ck):
                    score_d[k_pair] = float(sd_vec[j].item())
                    score_f[k_pair] = float(sf_vec[j].item())
                del out, enc, pos
            except torch.cuda.OutOfMemoryError:
                catcher.captured.clear()
                gc.collect()
                safe_cuda_empty_cache(device)
                if len(cp) <= 1:
                    raise
                mid_b = len(cp) // 2
                pending_v = [(cp[:mid_b], ck[:mid_b]), (cp[mid_b:], ck[mid_b:])] + pending_v
                continue
    finally:
        catcher.captured.clear()
        catcher.enabled = prev_en

    winners: Dict[str, Optional[str]] = {}
    for uid, tags in tags_by_uid.items():
        if len(tags) < 2:
            winners[uid] = tags[0] if tags else None
            continue
        best_tg: Optional[str] = None
        best_c = 0.0
        for tg in tags:
            other_d = max(score_d[(uid, j)] for j in tags if j != tg)
            other_f = max(score_f[(uid, j)] for j in tags if j != tg)
            c_val = min(score_d[(uid, tg)] - other_d, score_f[(uid, tg)] - other_f)
            if c_val > best_c:
                best_c = c_val
                best_tg = tg
        winners[uid] = best_tg if best_c > 0.0 else None
    return winners, probe_cnt


# =============================================================================

@torch.no_grad()
def verify_multi_proposals_cross_layer(
    model: Any,
    tokenizer: Any,
    catcher: PeakLayerCatcher,
    peak_weights: List[float],
    queries: List[Tuple[str, str, Dict[str, Any], str]],
    yes_ids: List[int],
    no_ids: List[int],
    device: torch.device,
    batch_size: int = 20,
) -> Dict[Tuple[str, str], Tuple[float, float]]:
    """
    Cross-layer (s_D, s_F) Yes/No log-odds verification for multi-label option proposals (`ChemBench`).
    Retains an option in a multi-answer set only when BOTH mid-deep and final layers affirm it.
    """
    if not queries:
        return {}
    prompts: List[str] = []
    keys: List[Tuple[str, str]] = []
    for uid, let, it, body_d in queries:
        opt_map = extract_option_text_map(it["post_condition_text"])
        opt_txt = opt_map.get(let, let)
        trimmed_body = body_d[-1200:] if len(body_d) > 1200 else body_d
        analysis_blk = f"Analysis:\n{trimmed_body}\n\n" if trimmed_body.strip() else ""
        prompts.append(render_chat_prompt(
            tokenizer,
            f"Problem Statement:\n{it['condition_text']}\n\n{it['post_condition_text']}\n\n"
            f"{analysis_blk}Candidate Verification:\n"
            f"According to the Problem Statement and verified conclusions in the Analysis above, is Option {let} "
            f"(\"{let}. {opt_txt}\") definitely a correct answer (and NOT rejected)? Respond immediately with Yes or No.",
        ))
        keys.append((uid, let))

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    s_p = [prompts[i] for i in order]
    s_k = [keys[i] for i in order]
    eff_m_bs = max(1, min(int(batch_size), 16))
    pending_m = [(s_p[st : st + eff_m_bs], s_k[st : st + eff_m_bs]) for st in range(0, len(s_p), eff_m_bs)]
    res: Dict[Tuple[str, str], Tuple[float, float]] = {}
    prev_en = catcher.enabled
    catcher.enabled = True
    try:
        while pending_m:
            cp, ck = pending_m.pop(0)
            try:
                enc = tokenizer(cp, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos, use_cache=False, logits_to_keep=1)
                sd_vec, sf_vec = catcher.compute_yesno_logodds(out.logits[:, -1, :], yes_ids, no_ids, peak_weights)
                catcher.captured.clear()
                for j, k_pair in enumerate(ck):
                    res[k_pair] = (float(sd_vec[j].item()), float(sf_vec[j].item()))
                del out, enc, pos
            except torch.cuda.OutOfMemoryError:
                catcher.captured.clear()
                gc.collect()
                safe_cuda_empty_cache(device)
                if len(cp) <= 1:
                    raise
                mid_b = len(cp) // 2
                pending_m = [(cp[:mid_b], ck[:mid_b]), (cp[mid_b:], ck[mid_b:])] + pending_m
                continue
    finally:
        catcher.captured.clear()
        catcher.enabled = prev_en
    return res


# =============================================================================
# 6. Unified External Baseline Runner (All Baselines With Active-Row Compaction)
# =============================================================================

@torch.no_grad()
def run_external_baseline(
    method: str,
    items: List[Dict[str, Any]],
    calib_items: List[Dict[str, Any]],
    model: Any,
    tokenizer: Any,
    catcher: PeakLayerCatcher,
    peak_weights: List[float],
    newline_ids: Set[int],
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    ckpt_path: str,
) -> Tuple[List[Dict[str, Any]], float]:
    catcher.enabled = False
    eos_ids = get_all_eos_token_ids(model, tokenizer)
    close_bracket_id = tokenizer.encode("]", add_special_tokens=False)[-1]
    n_layers = get_num_layers(model)
    dec_layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)
    mid_layer = max(1, (2 * n_layers) // 3)
    dola_step = max(4, n_layers // 12)
    dola_layers = sorted(set(max(1, min(n_layers - 2, l)) for l in range(n_layers // 2, (3 * n_layers) // 4 + 1, dola_step)))

    sorted_items = sort_items_unified(items)
    eff_bs = min(batch_size * 2, 256) if method == "Direct" else (max(8, int(batch_size * 0.75)) if method == "DoLa" else batch_size)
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

    embed_module = model.get_input_embeddings() if method == "Soft_Thinking" else None

    pending_chunks = iter_adaptive_batches(remaining_items, eff_bs, model, device, gen_budget=budget)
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
                if method == "DoLa":
                    lf = logits_last.float()
                    probs_f = F.softmax(lf, dim=-1)
                    max_p, _ = probs_f.max(dim=-1, keepdim=True)
                    plausible = probs_f >= (0.10 * max_p)
                    best_jsd = torch.full((Ba,), -1.0, dtype=torch.float32, device=device)
                    chosen_mid = lf
                    h_dl_stack = torch.stack([hook_cache[dl] for dl in dola_layers], dim=0)
                    ml_stack = apply_lm_head(model, final_norm(h_dl_stack)).float()
                    for k_dl in range(ml_stack.shape[0]):
                        ml = ml_stack[k_dl]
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
                if method == "Soft_Thinking":
                    assert embed_module is not None
                    top_p, top_idx = torch.topk(F.softmax(logits_last.float(), dim=-1), k=8, dim=-1)
                    keep_p = top_p >= (0.05 * top_p[:, :1])
                    w_p = (top_p * keep_p.float())
                    w_p = w_p / w_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    cand_e = embed_module(top_idx)
                    cont_e = (w_p.to(cand_e.dtype).unsqueeze(-1) * cand_e).sum(dim=1, keepdim=True)
                    disc_e = embed_module(nt).unsqueeze(1)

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

                    if method == "Soft_Thinking" and (not in_answer_mode[a_idx]) and (tid == close_bracket_id or len(gen_ids[orig_b]) % 4 == 0):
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
                            and len(gen_ids[orig_b]) >= 64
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

                amask = torch.cat([amask, torch.ones((len(active_orig), 1), dtype=amask.dtype, device=device)], dim=1)
                if method == "Soft_Thinking":
                    out = model(
                        inputs_embeds=soft_embeds_next,
                        attention_mask=amask,
                        position_ids=cur_pos,
                        past_key_values=past_kv,
                        use_cache=True,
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

        if b_idx_chunk % 20 == 0 or len(draft_by_uid) == len(items):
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
            catcher=catcher,
            prefixes=short_prefixes,
            peak_weights=peak_weights,
            use_deep_peak=False,
            alpha_deep=0.0,
            device=device,
            max_ans_tokens=16,
            batch_size=eff_bs,
        )
        for u, d_txt, d_len in zip(short_uids, dec_txts, dec_lens):
            tok_cnt_by_uid[u] += int(d_len)
            sp_f = re.sub(r"\[/?ANSWER\]", "", d_txt, flags=re.IGNORECASE).strip()
            body_d = strip_answer_tag_from_draft(draft_by_uid[u])
            draft_by_uid[u] = f"{body_d}\nFinal Answer: [ANSWER] {sp_f} [/ANSWER]"

    records: List[Dict[str, Any]] = []
    for it in items:
        assert not (_PROTECTED_GOLD_KEYS & set(it.keys())), f"Leakage guard tripped on {it['uid']}"
        u = it["uid"]
        qt = it["qtype"]
        final_raw = draft_by_uid[u]
        records.append({
            "uid": u,
            "benchmark": it["benchmark"],
            "sub_config": it.get("sub_config", ""),
            "qtype": qt,
            "method": method,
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


# =============================================================================
# 7. Proposed Final Method: Cross-Layer Consensus Readout (`Ours_Final` = CCR)
# =============================================================================

@torch.no_grad()
def run_ours_unified(
    method_name: str,
    enable_early_halt: bool,
    items: List[Dict[str, Any]],
    model: Any,
    tokenizer: Any,
    catcher: PeakLayerCatcher,
    peak_weights: List[float],
    newline_ids: Set[int],
    yes_ids: List[int],
    no_ids: List[int],
    device: torch.device,
    batch_size: int,
    max_new_tokens: int,
    ckpt_path: str,
    enable_deep_readout: bool = True,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Cross-Layer Consensus Readout (CCR / `Ours_Final`) across Single-Choice (`MedQA_USMLE`),
    Multi-Choice (`ChemBench`), and Numerical / Exact Scientific Calculation (`SciBench`, `ChemBench`).
    """
    eos_ids = get_all_eos_token_ids(model, tokenizer)
    close_bracket_id = tokenizer.encode("]", add_special_tokens=False)[-1]
    w_peak_t = torch.tensor(peak_weights, dtype=torch.float32, device=device)

    cue_str = "\nFinal Answer: [ANSWER]"
    cue_ids_1d = torch.tensor(tokenizer.encode(cue_str, add_special_tokens=False), dtype=torch.long, device=device)
    K_cue = int(cue_ids_1d.shape[0])

    opt_groups_by_uid: Dict[str, Dict[str, List[int]]] = {}
    for it in items:
        if it["qtype"] in ("mcq_single", "mcq_multi"):
            opt_groups_by_uid[it["uid"]] = build_option_token_groups(tokenizer, it["valid_letters"])

    sorted_items = sort_items_unified(items)
    milestone_steps = {48, 88, 128, 172, 224, 288}

    draft_by_uid: Dict[str, str] = {}
    tok_cnt_by_uid: Dict[str, int] = {}
    probe_tok_by_uid: Dict[str, int] = {it["uid"]: 0 for it in items}
    halt_reason_by_uid: Dict[str, str] = {}
    probe_probs_at_end: Dict[str, Tuple[Dict[str, float], Dict[str, float], float]] = {}
    band_unanimous_by_uid: Dict[str, bool] = {}
    open_span_diverged_by_uid: Dict[str, bool] = {}
    accumulated_sec = 0.0

    if os.path.exists(ckpt_path):
        saved = json.load(open(ckpt_path, "r", encoding="utf-8"))
        draft_by_uid = saved["draft_by_uid"]
        tok_cnt_by_uid = {k: int(v) for k, v in saved["tok_cnt_by_uid"].items()}
        probe_tok_by_uid.update({k: int(v) for k, v in saved["probe_tok_by_uid"].items()})
        halt_reason_by_uid = saved["halt_reason_by_uid"]
        probe_probs_at_end = {k: (v[0], v[1], float(v[2])) for k, v in saved["probe_probs_at_end"].items()}
        band_unanimous_by_uid = {k: bool(v) for k, v in saved.get("band_unanimous_by_uid", {}).items()}
        open_span_diverged_by_uid = {k: bool(v) for k, v in saved.get("open_span_diverged_by_uid", {}).items()}
        accumulated_sec = float(saved["accumulated_sec"])
        print(f"  [{method_name}] Resumed checkpoint ({len(draft_by_uid)}/{len(items)} items, {accumulated_sec:.1f}s)", flush=True)

    remaining_items = [it for it in sorted_items if it["uid"] not in draft_by_uid]

    safe_cuda_sync(device)
    t_seg_start = time.perf_counter()

    pending_chunks = iter_adaptive_batches(remaining_items, batch_size, model, device, gen_budget=max_new_tokens)
    b_idx_chunk = 0
    while pending_chunks:
        batch_it = pending_chunks.pop(0)
        B0 = len(batch_it)
        has_open_in_batch = any(it["qtype"] not in ("mcq_single", "mcq_multi") for it in batch_it)
        prompts = [build_prompt(tokenizer, it, "CoT") for it in batch_it]
        chunk_probe_backup = {it_b["uid"]: probe_tok_by_uid[it_b["uid"]] for it_b in batch_it}

        try:
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            amask = enc["attention_mask"]
            pids = (amask.long().cumsum(-1) - 1).clamp_min(0)

            catcher.enabled = False
            out = model(input_ids=enc["input_ids"], attention_mask=amask, position_ids=pids, use_cache=True, logits_to_keep=1)
            past_kv = get_cache_from_output(out)
            logits_last = out.logits[:, -1, :]
            del out, enc

            gen_ids: List[List[int]] = [[] for _ in range(B0)]
            ans_open_pos: List[int] = [-1] * B0
            in_open_ans_span: List[bool] = [False] * B0
            open_diverged: List[bool] = [False] * B0
            halt_tag = ["max_budget"] * B0
            prev_P: List[Optional[Dict[str, float]]] = [None] * B0
            prev_Q: List[Optional[Dict[str, float]]] = [None] * B0

            active_orig = list(range(B0))
            cur_pos = pids[:, -1:] + 1
            del pids

            for step in range(max_new_tokens):
                Ba = len(active_orig)
                nt = torch.argmax(logits_last, dim=-1)

                # Zero-extra-pass cross-layer agreement watch on numeric/exact items inside `[ANSWER] ... [/ANSWER]`
                if enable_deep_readout and has_open_in_batch and len(catcher.captured) == len(catcher.peak_layers_0):
                    watch_slots = [
                        a_i for a_i, orig_b in enumerate(active_orig)
                        if in_open_ans_span[orig_b] and (not open_diverged[orig_b])
                    ]
                    if watch_slots:
                        w_rows_t = torch.tensor(watch_slots, dtype=torch.long, device=device)
                        pk_w_lps, _ = catcher.compute_peak_and_out_logprobs(logits_last, row_indices=w_rows_t)
                        p_deep_w = torch.zeros_like(pk_w_lps[0])
                        for w_l, lp_w in zip(w_peak_t, pk_w_lps):
                            p_deep_w = p_deep_w + w_l * lp_w.exp()
                        deep_top_w = torch.argmax(p_deep_w, dim=-1).tolist()
                        for j_w, a_i in enumerate(watch_slots):
                            orig_b = active_orig[a_i]
                            tid_f = int(nt[a_i].item())
                            tid_d = int(deep_top_w[j_w])
                            if tid_d != tid_f:
                                s_f = tokenizer.decode([tid_f], skip_special_tokens=False)
                                if not s_f.lstrip().startswith("[/"):
                                    open_diverged[orig_b] = True
                catcher.captured.clear()

                nt_list = nt.tolist()
                slot_done = [False] * Ba
                is_milestone = enable_early_halt and ((step + 1) in milestone_steps)
                probe_active_slots: List[int] = []

                for a_idx, orig_b in enumerate(active_orig):
                    tid = nt_list[a_idx]
                    if tid in eos_ids:
                        slot_done[a_idx] = True
                        halt_tag[orig_b] = "natural_eos"
                        continue
                    gen_ids[orig_b].append(tid)

                    it_b = batch_it[orig_b]
                    qt_b = it_b["qtype"]

                    if qt_b not in ("mcq_single", "mcq_multi") and (not in_open_ans_span[orig_b]) and (tid == close_bracket_id or len(gen_ids[orig_b]) % 8 == 0):
                        tail_chk = tokenizer.decode(gen_ids[orig_b][-10:], skip_special_tokens=False).upper()
                        if "[ANSWER]" in tail_chk and "[/ANSWER]" not in tail_chk:
                            in_open_ans_span[orig_b] = True

                    if tid in newline_ids or (len(gen_ids[orig_b]) % 16 == 0) or tid == close_bracket_id:
                        hit_stop = check_stop_tag_window(gen_ids[orig_b], ans_open_pos, orig_b, tokenizer)
                        if hit_stop is not None:
                            slot_done[a_idx] = True
                            halt_tag[orig_b] = hit_stop
                            continue

                    if is_milestone and (not slot_done[a_idx]):
                        if qt_b == "mcq_single":
                            probe_active_slots.append(a_idx)
                        elif qt_b == "mcq_multi" and len(it_b.get("valid_letters", [])) <= 5 and (step + 1) >= 88:
                            probe_active_slots.append(a_idx)

                if all(slot_done) or step == max_new_tokens - 1:
                    break

                if any(slot_done):
                    keep_set = {a for a in range(Ba) if not slot_done[a]}
                    old_to_new = {}
                    keep_slots = []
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
                    probe_active_slots = [old_to_new[a] for a in probe_active_slots if a in old_to_new]

                Ba = len(active_orig)
                need_span_watch = bool(
                    enable_deep_readout
                    and has_open_in_batch
                    and any(in_open_ans_span[ob] and (not open_diverged[ob]) for ob in active_orig)
                )
                amask = torch.cat([amask, torch.ones((Ba, 1), dtype=amask.dtype, device=device)], dim=1)
                catcher.enabled = need_span_watch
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
                cur_pos = cur_pos + 1
                del out

                if probe_active_slots:
                    saved_watch = {lid: h_t for lid, h_t in catcher.captured.items()} if need_span_watch else {}
                    catcher.captured.clear()
                    for a_pc in probe_active_slots:
                        probe_tok_by_uid[batch_it[active_orig[a_pc]]["uid"]] += K_cue
                    kv_len_before = int(amask.shape[1])
                    snap_probe = snapshot_kv_cache(past_kv, kv_len_before, model=model, probe_len=K_cue + 2)
                    cue_batch = cue_ids_1d.unsqueeze(0).expand(Ba, K_cue)
                    probe_mask = torch.cat([amask, torch.ones((Ba, K_cue), dtype=amask.dtype, device=device)], dim=1)
                    probe_pos = cur_pos + torch.arange(K_cue, dtype=cur_pos.dtype, device=device).unsqueeze(0)

                    catcher.enabled = True
                    out_p = model(
                        input_ids=cue_batch,
                        attention_mask=probe_mask,
                        position_ids=probe_pos,
                        past_key_values=past_kv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    p_last_lg = out_p.logits[:, -1, :]
                    p_kv_after = get_cache_from_output(out_p)
                    del out_p
                    past_kv = restore_kv_cache(p_kv_after, snap_probe)
                    del snap_probe, p_kv_after
                    probe_rows_t = torch.tensor(probe_active_slots, dtype=torch.long, device=device)
                    pk_lps, o_lp = catcher.compute_peak_and_out_logprobs(p_last_lg, row_indices=probe_rows_t)
                    catcher.captured.clear()
                    catcher.enabled = False
                    del p_last_lg

                    halted_in_probe = [False] * Ba
                    for sub_r, a_idx in enumerate(probe_active_slots):
                        orig_b = active_orig[a_idx]
                        it_b = batch_it[orig_b]
                        u_b = it_b["uid"]
                        qt_b = it_b["qtype"]
                        vlets = it_b["valid_letters"]
                        draft_so_far = tokenizer.decode(gen_ids[orig_b], skip_special_tokens=True)

                        p_deep, p_out, m_deep, _ = option_probs_for_row(
                            sub_r, pk_lps, o_lp, opt_groups_by_uid[u_b], vlets, peak_weights
                        )
                        q_full, p_full = full_vocab_partition_for_row(
                            sub_r, pk_lps, o_lp, opt_groups_by_uid[u_b], vlets, peak_weights
                        )
                        unanim_t = is_peak_band_unanimous(sub_r, pk_lps, opt_groups_by_uid[u_b], vlets)
                        all_k = list(p_full.keys())
                        a_opt = {y: 0.5 * (p_out[y] + p_deep[y]) for y in vlets}
                        is_multi = (qt_b != "mcq_single")
                        y_d_full = max(all_k, key=lambda y: q_full[y])
                        y_o_full = max(all_k, key=lambda y: p_full[y])
                        both_committed_to_same_opt = (y_o_full != "__OTHER__") and (y_d_full == y_o_full)
                        r_star_a = (
                            min(
                                decision_flip_radius_star(p_out, coalition_mode=is_multi),
                                decision_flip_radius_star(p_deep, coalition_mode=is_multi),
                            )
                            if both_committed_to_same_opt
                            else 0.0
                        )

                        if prev_P[orig_b] is not None and prev_Q[orig_b] is not None and r_star_a > 0.0:
                            y_prev_p = max(vlets, key=lambda y: prev_P[orig_b][y])
                            y_prev_q = max(vlets, key=lambda y: prev_Q[orig_b][y])
                            b_star = max(
                                kl_to_consensus(p_out, a_opt),
                                kl_to_consensus(p_deep, a_opt),
                                kl_to_consensus(prev_P[orig_b], a_opt),
                                kl_to_consensus(prev_Q[orig_b], a_opt),
                            )
                            is_stable = (y_prev_p == y_o_full) and (y_prev_q == y_d_full) and (b_star < r_star_a)
                        else:
                            is_stable = False

                        prev_P[orig_b] = p_out if both_committed_to_same_opt else None
                        prev_Q[orig_b] = p_deep if both_committed_to_same_opt else None
                        cur_choice = y_o_full if both_committed_to_same_opt else max(vlets, key=lambda y: p_out[y])

                        if qt_b == "mcq_single":
                            scanned_single = draft_scanned_all_options(draft_so_far, vlets) or ((step + 1) >= 172)
                            anchor_ok = scanned_single and (not ends_mid_word_or_connective(draft_so_far))
                            if is_stable and anchor_ok:
                                halted_in_probe[a_idx] = True
                                halt_tag[orig_b] = f"early_halt_step_{step + 1}"
                                probe_probs_at_end[u_b] = (p_deep, p_out, m_deep)
                                band_unanimous_by_uid[u_b] = unanim_t
                                gen_ids[orig_b].append(opt_groups_by_uid[u_b][cur_choice][0])
                        else:
                            scanned_ok = draft_scanned_all_options(draft_so_far, vlets) or ((step + 1) >= 172)
                            runner_up_t = sorted((0.5 * (p_out[y] + p_deep[y]) for y in vlets), reverse=True)[1] if len(vlets) >= 2 else 0.0
                            multi_clear = (runner_up_t <= 0.04) and (not ends_mid_word_or_connective(draft_so_far))
                            if is_stable and scanned_ok and multi_clear:
                                halted_in_probe[a_idx] = True
                                halt_tag[orig_b] = f"early_halt_multi_step_{step + 1}"
                                probe_probs_at_end[u_b] = (p_deep, p_out, m_deep)
                                band_unanimous_by_uid[u_b] = unanim_t

                    if all(halted_in_probe):
                        break
                    if any(halted_in_probe):
                        keep_slots = [a for a in range(Ba) if not halted_in_probe[a]]
                        keep_t = torch.tensor(keep_slots, dtype=torch.long, device=device)
                        past_kv = compact_kv_cache_rows(past_kv, keep_t)
                        amask = amask.index_select(0, keep_t)
                        cur_pos = cur_pos.index_select(0, keep_t)
                        logits_last = logits_last.index_select(0, keep_t)
                        active_orig = [active_orig[a] for a in keep_slots]
                        if saved_watch:
                            saved_watch = {lid: h_t.index_select(0, keep_t) for lid, h_t in saved_watch.items()}
                    if saved_watch:
                        catcher.captured = saved_watch

            catcher.captured.clear()
            catcher.enabled = False
            del past_kv, amask, cur_pos, logits_last
        except torch.cuda.OutOfMemoryError:
            catcher.captured.clear()
            catcher.enabled = False
            for u_rb, v_rb in chunk_probe_backup.items():
                probe_tok_by_uid[u_rb] = v_rb
            gc.collect()
            safe_cuda_empty_cache(device)
            if B0 <= 1:
                raise
            mid_b = B0 // 2
            print(f"  [{method_name}] OOM on chunk B={B0}; auto-splitting into {mid_b} + {B0 - mid_b} (lossless).", flush=True)
            pending_chunks = [batch_it[:mid_b], batch_it[mid_b:]] + pending_chunks
            continue

        b_idx_chunk += 1
        for b, it_b in enumerate(batch_it):
            u_b = it_b["uid"]
            draft_by_uid[u_b] = tokenizer.decode(gen_ids[b], skip_special_tokens=True)
            tok_cnt_by_uid[u_b] = len(gen_ids[b])
            halt_reason_by_uid[u_b] = halt_tag[b]
            if it_b["qtype"] not in ("mcq_single", "mcq_multi"):
                open_span_diverged_by_uid[u_b] = bool(open_diverged[b])

        if b_idx_chunk % 20 == 0 or len(draft_by_uid) == len(items):
            safe_cuda_empty_cache(device)
            safe_cuda_sync(device)
            cur_tot_sec = accumulated_sec + (time.perf_counter() - t_seg_start)
            tmp_ckpt = ckpt_path + ".tmp"
            with open(tmp_ckpt, "w", encoding="utf-8") as f:
                json.dump({
                    "draft_by_uid": draft_by_uid,
                    "tok_cnt_by_uid": tok_cnt_by_uid,
                    "probe_tok_by_uid": probe_tok_by_uid,
                    "halt_reason_by_uid": halt_reason_by_uid,
                    "probe_probs_at_end": probe_probs_at_end,
                    "band_unanimous_by_uid": band_unanimous_by_uid,
                    "open_span_diverged_by_uid": open_span_diverged_by_uid,
                    "accumulated_sec": cur_tot_sec,
                }, f, ensure_ascii=False)
            os.replace(tmp_ckpt, ckpt_path)
            print(f"  [{method_name}] {len(draft_by_uid)}/{len(items)} generated ({cur_tot_sec:.1f}s)", flush=True)

    safe_cuda_sync(device)
    stage1_sec = accumulated_sec + (time.perf_counter() - t_seg_start)
    t_s2_start = time.perf_counter()

    # Stage 2: Cross-Layer Consensus Readout & Parameter-Free Conflict Verification
    mcq_items = [it for it in items if it["qtype"] in ("mcq_single", "mcq_multi")]
    open_items = [it for it in items if it["qtype"] not in ("mcq_single", "mcq_multi")]
    cue_space = "\nFinal Answer: [ANSWER] "

    # (2a) Unclosed `mcq_multi` finalization
    short_mcq_uids: List[str] = []
    short_mcq_prefixes: List[str] = []
    for it in mcq_items:
        u = it["uid"]
        raw_d = draft_by_uid[u]
        if it["qtype"] != "mcq_single" and needs_short_answer_finalization(it, raw_d, halt_reason_by_uid[u]):
            body_d = strip_answer_tag_from_draft(raw_d)
            r_cot = build_prompt(tokenizer, it, "CoT")
            short_mcq_uids.append(u)
            short_mcq_prefixes.append(r_cot + (body_d + cue_space if body_d else "Final Answer: [ANSWER] "))

    if short_mcq_prefixes:
        dec_txts, dec_lens = decode_short_answer_batch(
            model=model,
            tokenizer=tokenizer,
            catcher=catcher,
            prefixes=short_mcq_prefixes,
            peak_weights=peak_weights,
            use_deep_peak=bool(enable_deep_readout),
            alpha_deep=0.25 if enable_deep_readout else 0.0,
            device=device,
            max_ans_tokens=16,
            batch_size=batch_size,
        )
        for u, d_txt, d_len in zip(short_mcq_uids, dec_txts, dec_lens):
            tok_cnt_by_uid[u] += int(d_len)
            sp_m = clean_extracted_span(d_txt)
            body_d = strip_answer_tag_from_draft(draft_by_uid[u])
            draft_by_uid[u] = f"{body_d}\nFinal Answer: [ANSWER] {sp_m} [/ANSWER]"

    # (2b) Numeric / Exact-String truncated finalization + divergent answer-span C(y)>0 arbitration
    if open_items:
        need_f_uids: List[str] = []
        need_f_prefs: List[str] = []
        for it in open_items:
            u = it["uid"]
            raw_d = draft_by_uid[u]
            if needs_short_answer_finalization(it, raw_d, halt_reason_by_uid[u]):
                body_d = strip_answer_tag_from_draft(raw_d)
                r_cot = build_prompt(tokenizer, it, "CoT")
                need_f_uids.append(u)
                need_f_prefs.append(r_cot + (body_d + cue_space if body_d else "Final Answer: [ANSWER] "))

        if need_f_prefs:
            f_txts, f_lens = decode_short_answer_batch(
                model=model,
                tokenizer=tokenizer,
                catcher=catcher,
                prefixes=need_f_prefs,
                peak_weights=peak_weights,
                use_deep_peak=bool(enable_deep_readout),
                alpha_deep=0.35 if enable_deep_readout else 0.0,
                device=device,
                max_ans_tokens=16,
                batch_size=batch_size,
                prob_space=True,
            )
            for u, d_txt, d_len in zip(need_f_uids, f_txts, f_lens):
                tok_cnt_by_uid[u] += int(d_len)
                sp_f = clean_extracted_span(d_txt)
                body_d = strip_answer_tag_from_draft(draft_by_uid[u])
                draft_by_uid[u] = f"{body_d}\nFinal Answer: [ANSWER] {sp_f} [/ANSWER]"

        if enable_deep_readout:
            div_items = [it for it in open_items if open_span_diverged_by_uid.get(it["uid"], False)]
            if div_items:
                div_prefs: List[str] = []
                for it in div_items:
                    u = it["uid"]
                    body_d = strip_answer_tag_from_draft(draft_by_uid[u])
                    r_cot = build_prompt(tokenizer, it, "CoT")
                    div_prefs.append(r_cot + (body_d + cue_space if body_d else "Final Answer: [ANSWER] "))

                d_txts, d_lens = decode_short_answer_batch(
                    model=model,
                    tokenizer=tokenizer,
                    catcher=catcher,
                    prefixes=div_prefs,
                    peak_weights=peak_weights,
                    use_deep_peak=True,
                    alpha_deep=0.75,
                    device=device,
                    max_ans_tokens=14,
                    batch_size=batch_size,
                    prob_space=True,
                )

                open_conflicts: List[Tuple[str, Dict[str, Any], str, List[Tuple[str, str]]]] = []
                deep_cand_by_uid: Dict[str, str] = {}
                for it, d_txt, d_len in zip(div_items, d_txts, d_lens):
                    u = it["uid"]
                    probe_tok_by_uid[u] += int(d_len)
                    y_f = extract_answer_span(draft_by_uid[u])
                    y_d = clean_extracted_span(d_txt)
                    if not y_d:
                        continue
                    if sci_open_candidates_conflict(it, y_d, y_f):
                        deep_cand_by_uid[u] = y_d
                        if not canonicalize_sci_open_candidate(it, y_f):
                            body_d = strip_answer_tag_from_draft(draft_by_uid[u])
                            draft_by_uid[u] = f"{body_d}\nFinal Answer: [ANSWER] {y_d} [/ANSWER]"
                        else:
                            open_conflicts.append((
                                u,
                                it,
                                strip_answer_tag_from_draft(draft_by_uid[u]),
                                [("deep", y_d), ("final", y_f)],
                            ))

                if open_conflicts:
                    open_winners, open_ver_probes = verify_open_candidates_cross_layer(
                        model=model,
                        tokenizer=tokenizer,
                        catcher=catcher,
                        peak_weights=peak_weights,
                        open_conflicts=open_conflicts,
                        yes_ids=yes_ids,
                        no_ids=no_ids,
                        device=device,
                        batch_size=batch_size,
                    )
                    for u_c, add_p in open_ver_probes.items():
                        probe_tok_by_uid[u_c] += int(add_p)
                    for u_c, win_tag in open_winners.items():
                        if win_tag == "deep" and u_c in deep_cand_by_uid:
                            body_d = strip_answer_tag_from_draft(draft_by_uid[u_c])
                            draft_by_uid[u_c] = f"{body_d}\nFinal Answer: [ANSWER] {deep_cand_by_uid[u_c]} [/ANSWER]"

    # (2c) End-of-trace Cross-Layer Option Readout for MCQs not already halted in Stage 1
    need_mcq_probe = [it for it in mcq_items if it["uid"] not in probe_probs_at_end]
    if need_mcq_probe:
        catcher.enabled = True
        pr_pairs = []
        stage2_cue = "\nFinal Answer: [ANSWER]"
        for it in need_mcq_probe:
            u = it["uid"]
            probe_tok_by_uid[u] += K_cue
            b_d = strip_answer_tag_from_draft(draft_by_uid[u])
            r_cot = build_prompt(tokenizer, it, "CoT")
            pr_pairs.append((it, r_cot + (b_d + stage2_cue if b_d else "Final Answer: [ANSWER]")))
        pr_pairs.sort(key=lambda x: len(x[1]))

        eff_m_bs = max(1, min(int(batch_size), 16))
        pending_m = [pr_pairs[st : st + eff_m_bs] for st in range(0, len(pr_pairs), eff_m_bs)]
        try:
            while pending_m:
                chunk = pending_m.pop(0)
                sub_it = [x[0] for x in chunk]
                sub_pr = [x[1] for x in chunk]
                try:
                    enc_m = tokenizer(sub_pr, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                    pos_m = (enc_m["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
                    out_m = model(input_ids=enc_m["input_ids"], attention_mask=enc_m["attention_mask"], position_ids=pos_m, use_cache=False, logits_to_keep=1)
                    cand_m = sorted({tid for it in sub_it for ids in opt_groups_by_uid[it["uid"]].values() for tid in ids})
                    cpos_m = {tid: ci for ci, tid in enumerate(cand_m)}
                    pk_sub_m, out_sub_m = catcher.compute_subvocab_logits(out_m.logits[:, -1, :], cand_m)
                    fast_rows_m = option_probs_from_subvocab_batch(pk_sub_m, out_sub_m, cpos_m, sub_it, opt_groups_by_uid, peak_weights)
                    for j, (it, (p_d, p_o, m_d, _)) in enumerate(zip(sub_it, fast_rows_m)):
                        u = it["uid"]
                        probe_probs_at_end[u] = (p_d, p_o, m_d)
                        og_u = opt_groups_by_uid[u]
                        tops_u = set()
                        for k_l in range(pk_sub_m.shape[0]):
                            best_l = max(
                                it["valid_letters"],
                                key=lambda let: (
                                    float(pk_sub_m[k_l, j, cpos_m[og_u[let][0]]].item())
                                    if len(og_u[let]) == 1
                                    else float(torch.logsumexp(pk_sub_m[k_l, j, [cpos_m[tid] for tid in og_u[let]]], dim=-1).item())
                                ),
                            )
                            tops_u.add(best_l)
                        band_unanimous_by_uid[u] = len(tops_u) == 1
                    catcher.captured.clear()
                    del out_m, enc_m, pos_m
                except torch.cuda.OutOfMemoryError:
                    catcher.captured.clear()
                    gc.collect()
                    safe_cuda_empty_cache(device)
                    if len(chunk) <= 1:
                        raise
                    mid_b = len(chunk) // 2
                    pending_m = [chunk[:mid_b], chunk[mid_b:]] + pending_m
                    continue
        finally:
            catcher.captured.clear()
            catcher.enabled = False

    # (2d) Cross-layer Yes/No verification on `mcq_multi` items proposing >= 2 letters
    multi_queries: List[Tuple[str, str, Dict[str, Any], str]] = []
    proposed_multi_by_uid: Dict[str, Set[str]] = {}
    for it in mcq_items:
        u = it["uid"]
        if it["qtype"] != "mcq_multi":
            continue
        s_prop = parse_mcq_letters(draft_by_uid[u], set(it["valid_letters"]), single_choice=False)
        proposed_multi_by_uid[u] = s_prop
        if len(s_prop) >= 2:
            body_u = strip_answer_tag_from_draft(draft_by_uid[u])
            for let in sorted(s_prop):
                multi_queries.append((u, let, it, body_u))

    cached_multi_sc: Dict[Tuple[str, str], Tuple[float, float]] = {}
    if multi_queries:
        cached_multi_sc = verify_multi_proposals_cross_layer(
            model=model,
            tokenizer=tokenizer,
            catcher=catcher,
            peak_weights=peak_weights,
            queries=multi_queries,
            yes_ids=yes_ids,
            no_ids=no_ids,
            device=device,
            batch_size=batch_size,
        )
        for u_m, _let_m, _it_m, _bd_m in multi_queries:
            probe_tok_by_uid[u_m] += 1

    # (2e) Parameter-free C(i) > 0 Conflict Verification on MCQs with end-of-reasoning layer conflict
    conflict_entries: List[Tuple[str, Dict[str, Any], str]] = []
    if enable_deep_readout:
        for it in mcq_items:
            u = it["uid"]
            qt = it["qtype"]
            if qt == "mcq_multi" and len(proposed_multi_by_uid.get(u, set())) >= 2:
                continue
            p_d, p_o, _ = probe_probs_at_end[u]
            y_d_end = max(it["valid_letters"], key=lambda y: p_d[y])
            y_o_end = max(it["valid_letters"], key=lambda y: p_o[y])
            raw_cur = draft_by_uid[u]
            has_tag = ("[ANSWER]" in raw_cur.upper()) and (not halt_reason_by_uid[u].startswith("early_halt_"))
            s_nat_chk = (
                parse_mcq_letters(raw_cur, set(it["valid_letters"]), single_choice=(qt == "mcq_single"))
                if has_tag
                else set()
            )
            y_nat_chk = next(iter(s_nat_chk)) if len(s_nat_chk) == 1 else None
            if (y_d_end != y_o_end) or (y_nat_chk is not None and y_nat_chk != y_d_end):
                conflict_entries.append((u, it, strip_answer_tag_from_draft(raw_cur)))

    verified_conflict_winner: Dict[str, Optional[str]] = {}
    if conflict_entries:
        verified_conflict_winner, ver_probes = verify_conflict_options_cross_layer(
            model=model,
            tokenizer=tokenizer,
            catcher=catcher,
            peak_weights=peak_weights,
            conflict_entries=conflict_entries,
            yes_ids=yes_ids,
            no_ids=no_ids,
            device=device,
            batch_size=batch_size,
        )
        for u_c, add_p in ver_probes.items():
            probe_tok_by_uid[u_c] += int(add_p)

    records: List[Dict[str, Any]] = []
    for it in items:
        u = it["uid"]
        qt = it["qtype"]
        raw_cur = draft_by_uid[u]
        body_u = strip_answer_tag_from_draft(raw_cur)

        w_d = 0.50 if enable_deep_readout else 0.0
        w_o = 1.0 - w_d
        has_explicit_tag = ("[ANSWER]" in raw_cur.upper()) and (not halt_reason_by_uid[u].startswith("early_halt_"))
        if qt == "mcq_single":
            p_d, p_o, _ = probe_probs_at_end[u]
            y_d_end = max(it["valid_letters"], key=lambda y: p_d[y])
            y_o_end = max(it["valid_letters"], key=lambda y: p_o[y])
            p_comb = {y: w_d * p_d[y] + w_o * p_o[y] for y in it["valid_letters"]}
            y_comb = max(it["valid_letters"], key=lambda y: p_comb[y])
            s_nat = parse_mcq_letters(raw_cur, set(it["valid_letters"]), single_choice=True) if has_explicit_tag else set()
            y_nat = next(iter(s_nat)) if len(s_nat) == 1 else None

            if not enable_deep_readout:
                best_y = y_nat if y_nat is not None else y_o_end
            elif (y_d_end == y_o_end) and (y_nat is None or y_nat == y_o_end):
                best_y = y_o_end
            else:
                z_win = verified_conflict_winner.get(u)
                if z_win is not None and (y_nat is None or z_win in (y_d_end, y_o_end, y_nat)):
                    best_y = z_win
                elif y_nat is not None:
                    best_y = y_nat
                else:
                    best_y = y_comb
            final_raw = f"{body_u}\nFinal Answer: [ANSWER] {best_y} [/ANSWER]"
        elif qt == "mcq_multi":
            s_prop = proposed_multi_by_uid.get(u, set())
            p_d, p_o, _ = probe_probs_at_end[u]
            y_d_end = max(it["valid_letters"], key=lambda y: p_d[y])
            y_o_end = max(it["valid_letters"], key=lambda y: p_o[y])
            p_comb = {y: w_d * p_d[y] + w_o * p_o[y] for y in it["valid_letters"]}
            y_comb = max(it["valid_letters"], key=lambda y: p_comb[y])
            if len(s_prop) == 0:
                if not enable_deep_readout:
                    chosen_set = {y_o_end}
                elif y_d_end == y_o_end:
                    chosen_set = {y_o_end}
                else:
                    z_win = verified_conflict_winner.get(u)
                    chosen_set = {z_win} if z_win is not None else {y_comb}
            elif len(s_prop) == 1:
                y_nat = next(iter(s_prop))
                if not enable_deep_readout:
                    chosen_set = {y_nat}
                elif (y_d_end == y_o_end) and (y_nat == y_o_end):
                    chosen_set = {y_nat}
                else:
                    z_win = verified_conflict_winner.get(u)
                    if z_win is not None and z_win in (y_d_end, y_o_end, y_nat):
                        chosen_set = {z_win}
                    elif not has_explicit_tag:
                        chosen_set = {y_comb}
                    else:
                        chosen_set = {y_nat}
            else:
                if enable_deep_readout:
                    affirmed = {y for y in s_prop if min(cached_multi_sc[(u, y)][0], cached_multi_sc[(u, y)][1]) > 0.0}
                else:
                    affirmed = {y for y in s_prop if cached_multi_sc[(u, y)][1] > 0.0}
                if affirmed:
                    chosen_set = affirmed
                else:
                    best_single = max(
                        s_prop,
                        key=lambda y: min(
                            cached_multi_sc[(u, y)][0] - max(cached_multi_sc[(u, j)][0] for j in s_prop if j != y),
                            cached_multi_sc[(u, y)][1] - max(cached_multi_sc[(u, j)][1] for j in s_prop if j != y),
                        )
                        if enable_deep_readout
                        else cached_multi_sc[(u, y)][1],
                    )
                    chosen_set = {best_single}
            ans_s = ", ".join(sorted(chosen_set))
            final_raw = f"{body_u}\nFinal Answer: [ANSWER] {ans_s} [/ANSWER]"
        else:
            final_raw = raw_cur

        assert not (_PROTECTED_GOLD_KEYS & set(it.keys())), f"Leakage guard tripped on {it['uid']}"
        records.append({
            "uid": u,
            "benchmark": it["benchmark"],
            "sub_config": it.get("sub_config", ""),
            "qtype": qt,
            "method": method_name,
            "gen_tokens": int(tok_cnt_by_uid[u]),
            "probe_tokens": int(probe_tok_by_uid[u]),
            "halt_reason": halt_reason_by_uid[u],
            "raw_output": final_raw,
        })

    catcher.captured.clear()
    safe_cuda_empty_cache(device)
    safe_cuda_sync(device)
    total_elapsed = stage1_sec + (time.perf_counter() - t_s2_start)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return records, total_elapsed


# =============================================================================
# 8. Summary, Multi-GPU Atomic Method Claiming & CLI Entry Point
# =============================================================================

def summarize_method_full(
    items: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
    elapsed_sec: float,
    cot_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    n_tot = len(records)
    n_ok = sum(1 for r in records if r["correct"])
    avg_tok = sum(r["gen_tokens"] for r in records) / max(1, n_tot)
    avg_probe = sum(r.get("probe_tokens", 0) for r in records) / max(1, n_tot)
    halts = sum(1 for r in records if r["halt_reason"].startswith("early_halt_") or r["halt_reason"] == "shortcut_halt")

    by_bench: Dict[str, Any] = {}
    present_benches = [b for b in BENCHMARK_ORDER if any(r["benchmark"] == b for r in records)]
    if not present_benches:
        present_benches = sorted({r["benchmark"] for r in records})

    for bname in present_benches:
        sub = [r for r in records if r["benchmark"] == bname]
        b_ok = sum(1 for r in sub if r["correct"])
        b_tok = sum(r["gen_tokens"] for r in sub) / max(1, len(sub))
        b_probe = sum(r.get("probe_tokens", 0) for r in sub) / max(1, len(sub))
        b_halt = sum(1 for r in sub if r["halt_reason"].startswith("early_halt_") or r["halt_reason"] == "shortcut_halt")
        by_bench[bname] = {
            "correct": b_ok,
            "total": len(sub),
            "acc_pct": round(100.0 * b_ok / max(1, len(sub)), 2),
            "avg_tokens": round(b_tok, 1),
            "avg_probe_tokens": round(b_probe, 1),
            "early_halt_count": b_halt,
        }

    macro_acc = sum(by_bench[b]["acc_pct"] for b in present_benches) / max(1, len(present_benches))

    item_map = {it["uid"]: it for it in items}
    cb_1g = [r for r in records if r["benchmark"] == "ChemBench" and r["qtype"] == "mcq_multi" and len(item_map[r["uid"]].get("gold_letters", [])) == 1]
    cb_2g = [r for r in records if r["benchmark"] == "ChemBench" and r["qtype"] == "mcq_multi" and len(item_map[r["uid"]].get("gold_letters", [])) >= 2]
    cb_nu = [r for r in records if r["benchmark"] == "ChemBench" and r["qtype"] == "numeric"]
    chem_subtypes = {
        "mcq_1gold": f"{sum(1 for r in cb_1g if r['correct'])}/{len(cb_1g)}",
        "mcq_2plus_gold": f"{sum(1 for r in cb_2g if r['correct'])}/{len(cb_2g)}",
        "numeric": f"{sum(1 for r in cb_nu if r['correct'])}/{len(cb_nu)}",
    }

    vs_cot = {}
    if cot_map is not None:
        rescued = sum(1 for r in records if r["correct"] and (not cot_map[r["uid"]]["correct"]))
        broken = sum(1 for r in records if (not r["correct"]) and cot_map[r["uid"]]["correct"])
        vs_cot = {"rescued": rescued, "broken": broken, "net_gain_items": rescued - broken}

    return {
        "overall_correct": n_ok,
        "overall_total": n_tot,
        "micro_acc_pct": round(100.0 * n_ok / max(1, n_tot), 2),
        "macro_acc_3bench_pct": round(macro_acc, 2),
        "avg_gen_tokens": round(avg_tok, 1),
        "avg_probe_tokens": round(avg_probe, 1),
        "avg_total_tokens_incl_probes": round(avg_tok + avg_probe, 1),
        "total_wall_sec": round(elapsed_sec, 1),
        "early_halt_count": halts,
        "chembench_subtypes": chem_subtypes,
        "vs_CoT": vs_cot,
        "by_benchmark": by_bench,
    }


def _try_atomic_claim_method(out_dir: str, method_name: str) -> bool:
    claim_dir = os.path.join(out_dir, f".claim_{method_name}")
    try:
        os.mkdir(claim_dir)
        with open(os.path.join(claim_dir, "owner.txt"), "w", encoding="utf-8") as f:
            f.write(f"{socket.gethostname()}:{os.getpid()}\n")
        return True
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            return False
        raise


def _worker_entry(args_dict: Dict[str, Any]) -> None:
    args = argparse.Namespace(**args_dict)
    _run_core(args)


def _run_core(args: argparse.Namespace) -> None:
    bundle_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(args.out_dir, exist_ok=True)

    if args.items_json and os.path.exists(args.items_json):
        with open(args.items_json, "r", encoding="utf-8") as f:
            items = json.load(f)
        calib_fallback = os.path.join(os.path.dirname(args.items_json), "pid_calibration16.json")
        if not os.path.exists(calib_fallback):
            calib_fallback = os.path.join(bundle_dir, "data", "pid_calibration16.json")
        calib_items = json.load(open(calib_fallback, "r", encoding="utf-8")) if os.path.exists(calib_fallback) else []
        verify_self_grading_all4750(items)
    else:
        items, calib_items = load_sci4750_manifest(args.out_dir, bundle_dir)

    if args.limit_per_bench > 0:
        sliced: List[Dict[str, Any]] = []
        cnt: Dict[str, int] = {}
        for it in items:
            b = it["benchmark"]
            if cnt.get(b, 0) < args.limit_per_bench:
                sliced.append(it)
                cnt[b] = cnt.get(b, 0) + 1
        items = sliced

    if args.force_cpu:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type != "cuda":
        dtype = torch.bfloat16 if args.dtype_mode == "bf16" else torch.float32
    elif args.dtype_mode == "bf16" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif args.dtype_mode == "fp16":
        dtype = torch.float16
    elif args.dtype_mode == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    target_methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for mname in target_methods:
        if mname not in ALL_SUPPORTED_METHODS:
            raise ValueError(f"Unknown method {mname!r}; supported={ALL_SUPPORTED_METHODS}")

    print(f"[SCI-4750] Loading frozen {args.model_id} ({dtype}) on {device} | items={len(items)} | bs={args.batch_size}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=args.hf_cache)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    newline_ids = get_true_newline_token_ids(tokenizer)
    yes_ids, no_ids = build_yes_no_token_groups(tokenizer)

    model = load_frozen_language_model(args.model_id, dtype, args.hf_cache, device)
    preflight_report = run_all_gpu_preflights(model, tokenizer, device)
    host_pid = f"{socket.gethostname()}.{os.getpid()}"
    pf_tmp = os.path.join(args.out_dir, f"preflight_report.{host_pid}.tmp")
    with open(pf_tmp, "w", encoding="utf-8") as pf_f:
        json.dump(preflight_report, pf_f, indent=2)
    os.replace(pf_tmp, os.path.join(args.out_dir, "preflight_report.json"))

    # Signal ready file AFTER model weights are loaded to GPU VRAM & preflight passed (prevents 64 GiB dual-load RAM spikes)
    if args.worker_ready_file:
        r_tmp = f"{args.worker_ready_file}.{host_pid}.tmp"
        with open(r_tmp, "w", encoding="utf-8") as rf:
            rf.write(f"ready:{host_pid}\n")
        os.replace(r_tmp, args.worker_ready_file)

    n_layers = get_num_layers(model)
    is_hybrid = has_hybrid_linear_attention(model)
    is_sliding = has_sliding_global_interleave(model)
    peak_layers_0, peak_weights = get_deep_peak_band(n_layers, model=model)
    catcher = PeakLayerCatcher(model, peak_layers_0)
    print(
        f"[SCI-4750] Model layers={n_layers} (hybrid_linear={is_hybrid}, sliding_global={is_sliding}) | "
        f"peak_layers_1idx={[i+1 for i in peak_layers_0]} | weights={[round(w, 3) for w in peak_weights]}",
        flush=True,
    )

    summary_path = os.path.join(args.out_dir, "summary_full4750.json")
    summary_by_method: Dict[str, Any] = {}
    if os.path.exists(summary_path):
        try:
            summary_by_method = json.load(open(summary_path, "r", encoding="utf-8")).get("methods", {})
        except Exception:
            pass

    cot_map: Optional[Dict[str, Dict[str, Any]]] = None
    cot_pred_file = os.path.join(args.out_dir, "preds_CoT.jsonl")
    if os.path.exists(cot_pred_file):
        cot_loaded = [json.loads(ln) for ln in open(cot_pred_file, "r", encoding="utf-8") if ln.strip()]
        if len(cot_loaded) == len(items):
            cot_map = {r["uid"]: r for r in cot_loaded}

    try:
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
                    summary_by_method[mname] = summarize_method_full(items, loaded, elap, cot_map)
                    continue

            if args.claim_lock and (not _try_atomic_claim_method(args.out_dir, mname)):
                print(f"[SKIP-CLAIMED-BY-PEER] {mname}", flush=True)
                continue

            infer_items = strip_gold_fields_for_inference(items)
            gold_by_uid = {it["uid"]: it for it in items}

            print(f"\n================ RUNNING {mname} (N={len(items)}, bs={args.batch_size}) ================", flush=True)
            if mname in ("Ours_Final", "Ours_FullLen", "Ours_NoDeepReadout"):
                recs, elap = run_ours_unified(
                    method_name=mname,
                    enable_early_halt=(mname != "Ours_FullLen"),
                    enable_deep_readout=(mname != "Ours_NoDeepReadout"),
                    items=infer_items,
                    model=model,
                    tokenizer=tokenizer,
                    catcher=catcher,
                    peak_weights=peak_weights,
                    newline_ids=newline_ids,
                    yes_ids=yes_ids,
                    no_ids=no_ids,
                    device=device,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    ckpt_path=ckpt_path,
                )
            else:
                recs, elap = run_external_baseline(
                    method=mname,
                    items=infer_items,
                    calib_items=calib_items,
                    model=model,
                    tokenizer=tokenizer,
                    catcher=catcher,
                    peak_weights=peak_weights,
                    newline_ids=newline_ids,
                    device=device,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    ckpt_path=ckpt_path,
                )

            # Grade strictly AFTER all inference/verification finishes using gold_by_uid
            for r in recs:
                git = gold_by_uid[r["uid"]]
                gqt = git["qtype"]
                ok, pred_s = grade_item(git, r["raw_output"])
                gold_s = (
                    ",".join(sorted(git["gold_letters"]))
                    if gqt in ("mcq_single", "mcq_multi")
                    else str(git.get("gold_number", git.get("gold_text", "")))
                )
                r["correct"] = bool(ok)
                r["pred"] = pred_s
                r["gold"] = gold_s

            uid_order = {it["uid"]: i for i, it in enumerate(items)}
            recs.sort(key=lambda r: uid_order[r["uid"]])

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

            msum = summarize_method_full(items, recs, elap, cot_map)
            if os.path.exists(summary_path):
                try:
                    latest_methods = json.load(open(summary_path, "r", encoding="utf-8")).get("methods", {})
                    summary_by_method.update(latest_methods)
                except Exception:
                    pass
            summary_by_method[mname] = msum
            bb = msum["by_benchmark"]
            med_b = bb.get("MedQA_USMLE", {"acc_pct": 0.0, "avg_tokens": 0.0})
            sci_b = bb.get("SciBench", {"acc_pct": 0.0, "avg_tokens": 0.0})
            chm_b = bb.get("ChemBench", {"acc_pct": 0.0, "avg_tokens": 0.0})
            print(
                f"[DONE] {mname:18s} | Micro={msum['micro_acc_pct']:5.2f}% | Macro={msum['macro_acc_3bench_pct']:5.2f}% | "
                f"Med={med_b['acc_pct']:5.2f}%({med_b['avg_tokens']:5.1f}t) | "
                f"Sci={sci_b['acc_pct']:5.2f}%({sci_b['avg_tokens']:5.1f}t) | "
                f"Chem={chm_b['acc_pct']:5.2f}%({chm_b['avg_tokens']:5.1f}t) | "
                f"GenTok={msum['avg_gen_tokens']:5.1f} | ProbeTok={msum['avg_probe_tokens']:4.1f} | Time={msum['total_wall_sec']:6.1f}s",
                flush=True,
            )

            if not args.claim_lock:
                tmp_sum = f"{summary_path}.{host_pid}.tmp"
                with open(tmp_sum, "w", encoding="utf-8") as f:
                    json.dump({
                        "model_id": args.model_id,
                        "dtype": str(dtype),
                        "total_items": len(items),
                        "methods": summary_by_method,
                    }, f, ensure_ascii=False, indent=2)
                os.replace(tmp_sum, summary_path)
    finally:
        catcher.close()

    print("\n=== TARGET METHODS EXECUTION COMPLETE ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--hf_cache", type=str, default="/workspace/root/data/chd/chd/hf_home/hub")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=28)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit_per_bench", type=int, default=0)
    parser.add_argument("--dtype_mode", type=str, default="bf16", choices=["bf16", "fp16", "fp32", "auto"])
    parser.add_argument("--methods", type=str, default=",".join(MAIN_9_METHODS))
    parser.add_argument("--items_json", type=str, default="")
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--claim_lock", action="store_true", help="Atomically claim methods across multi-GPU workers")
    parser.add_argument("--worker_ready_file", type=str, default="", help="Signal file written once model weights are on GPU")
    parser.add_argument("--hard_timeout_min", type=float, default=0.0)
    args = parser.parse_args()

    if args.hard_timeout_min and args.hard_timeout_min > 0.0:
        ctx = mp.get_context("spawn")
        child_args = vars(args).copy()
        child_args["hard_timeout_min"] = 0.0
        proc = ctx.Process(target=_worker_entry, args=(child_args,))
        proc.start()
        proc.join(timeout=float(args.hard_timeout_min) * 60.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=10.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5.0)
            raise TimeoutError(f"Worker exceeded hard_timeout_min={args.hard_timeout_min}")
        if proc.exitcode != 0:
            sys.exit(proc.exitcode if proc.exitcode is not None else 1)
        return

    _run_core(args)


if __name__ == "__main__":
    main()
