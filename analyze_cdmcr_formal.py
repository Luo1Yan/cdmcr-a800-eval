#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official Statistical, Per-Dataset Vector-Dominance, & Baseline-Reconciliation Analyzer for ACL 2027 Locked `CD-MCR` Suite.

Reconciles `preds_CDMCR_Full.jsonl` (and optional ablation arms) in `--results_dir`
with already-completed external baseline `preds_*.jsonl` files in `--baseline_dir` (read-only, zero baseline re-runs!),
computing:
  1. Micro-overall accuracy, Macro-average accuracy, per-benchmark accuracy.
  2. Honest `avg_gen_tokens`, `avg_probe_tokens`, `avg_total_tokens = avg_gen_tokens + avg_probe_tokens`, and runtime.
  3. Per-dataset Vector Dominance `Delta_SOTA(d) = M_ours(d) - max_ext M_ext(d)` and token delta vs `CoT`.
  4. Paired two-sided exact McNemar p-values & 5,000-resample paired bootstrap 95% CIs vs `CoT` (overall + per-benchmark).
  5. Sub-domain breakdowns (`ChemBench` 9 domains on `sci4750`; `Compositional_Celebrities` 17 categories on `comp9344`).
"""

import argparse
import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple


EXTERNAL_METHODS = (
    "Direct",
    "CoT",
    "Plan_and_Solve",
    "Self_Ask",
    "DoLa",
    "Soft_Thinking",
    "PID_Steering",
    "Dynamic_Shortcut",
)

METHOD_ORDER = [
    "Direct",
    "CoT",
    "Plan_and_Solve",
    "Self_Ask",
    "DoLa",
    "Soft_Thinking",
    "PID_Steering",
    "Dynamic_Shortcut",
    "CMI_MSB",
    "CDMCR_NoLatent",
    "CDMCR_ZeroFlip",
    "CDMCR_NoOpenMidStop",
    "CDMCR_Full",
]


def mcnemar_exact_p(b_rescued: int, c_broken: int) -> float:
    n = b_rescued + c_broken
    if n == 0:
        return 1.0
    k = min(b_rescued, c_broken)
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    tail_prob = 0.0
    for i in range(k + 1):
        log_p = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        if log_p > -745.0:
            tail_prob += math.exp(log_p)
    return min(1.0, 2.0 * tail_prob)


def paired_bootstrap_ci(
    target_ok: List[int],
    ref_ok: List[int],
    n_boot: int = 5000,
    seed: int = 2027,
) -> Tuple[float, float]:
    assert len(target_ok) == len(ref_ok)
    n = len(target_ok)
    if n == 0:
        return 0.0, 0.0
    diffs = [float(t - r) for t, r in zip(target_ok, ref_ok)]
    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(100.0 * s / n)
    boot_means.sort()
    return round(boot_means[int(0.025 * n_boot)], 2), round(boot_means[int(0.975 * n_boot)], 2)


def load_preds(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def analyze_reconciled(
    res_dir: str,
    baseline_dir: Optional[str],
    manifest_path: Optional[str],
) -> Dict[str, Any]:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    manifest_cands = [
        p for p in [
            manifest_path,
            os.path.join(res_dir, "full4750_items_manifest.json"),
            os.path.join(res_dir, "comp_logiqa_9344_manifest.json"),
            os.path.join(res_dir, "local300_5bench_manifest.json"),
            os.path.join(baseline_dir, "full4750_items_manifest.json") if baseline_dir else None,
            os.path.join(baseline_dir, "comp_logiqa_9344_manifest.json") if baseline_dir else None,
            os.path.join(baseline_dir, "local300_5bench_manifest.json") if baseline_dir else None,
        ]
        if p and os.path.isfile(p)
    ]
    items: List[Dict[str, Any]] = json.load(open(manifest_cands[0], "r", encoding="utf-8")) if manifest_cands else []
    item_by_uid = {it["uid"]: it for it in items}

    preds_by_method: Dict[str, Dict[str, Dict[str, Any]]] = {}
    times_by_method: Dict[str, float] = {}
    source_by_method: Dict[str, str] = {}

    search_dirs = [d for d in [baseline_dir, res_dir] if d and os.path.isdir(d)]
    for sdir in search_dirs:
        for m in METHOD_ORDER:
            p_file = os.path.join(sdir, f"preds_{m}.jsonl")
            t_file = os.path.join(sdir, f"time_{m}.json")
            if os.path.isfile(p_file):
                rows = load_preds(p_file)
                if rows:
                    preds_by_method[m] = {r["uid"]: r for r in rows}
                    source_by_method[m] = sdir
            if os.path.isfile(t_file):
                try:
                    times_by_method[m] = float(json.load(open(t_file, "r", encoding="utf-8"))["elapsed_sec"])
                except Exception:
                    pass

    if not item_by_uid and preds_by_method:
        any_rows = next(iter(preds_by_method.values()))
        if len(any_rows) == 300:
            auto_mf = os.path.join(this_dir, "data", "local300_5bench_manifest.json")
        else:
            any_bench = next(iter(any_rows.values())).get("benchmark", "")
            auto_mf = (
                os.path.join(this_dir, "data", "full4750_items_manifest.json")
                if any_bench in ("MedQA_USMLE", "SciBench", "ChemBench")
                else os.path.join(this_dir, "data", "comp_logiqa_9344_manifest.json")
            )
        if os.path.isfile(auto_mf):
            items = json.load(open(auto_mf, "r", encoding="utf-8"))
            item_by_uid = {it["uid"]: it for it in items}

    cot_map = preds_by_method.get("CoT")
    ordered_present = [m for m in METHOD_ORDER if m in preds_by_method]
    report_methods: Dict[str, Any] = {}
    all_bench_order = ("MedQA_USMLE", "SciBench", "ChemBench", "Compositional_Celebrities", "LogiQA")

    for m in ordered_present:
        rmap = preds_by_method[m]
        rows = list(rmap.values())
        n_tot = len(rows)
        n_ok = sum(1 for r in rows if r["correct"])
        present_b = [b for b in all_bench_order if any(r["benchmark"] == b for r in rows)]
        by_b: Dict[str, Any] = {}
        for b in present_b:
            sub = [r for r in rows if r["benchmark"] == b]
            bok = sum(1 for r in sub if r["correct"])
            bgen = sum(int(r.get("gen_tokens", r.get("tokens", 0))) for r in sub) / max(1, len(sub))
            bprb = sum(int(r.get("probe_tokens", 0)) for r in sub) / max(1, len(sub))
            by_b[b] = {
                "correct": bok,
                "total": len(sub),
                "acc_pct": round(100.0 * bok / max(1, len(sub)), 2),
                "avg_gen_tokens": round(bgen, 1),
                "avg_probe_tokens": round(bprb, 1),
                "avg_total_tokens": round(bgen + bprb, 1),
            }
        macro_acc = round(sum(by_b[b]["acc_pct"] for b in present_b) / max(1, len(present_b)), 2)
        avg_gen = sum(int(r.get("gen_tokens", r.get("tokens", 0))) for r in rows) / max(1, n_tot)
        avg_prb = sum(int(r.get("probe_tokens", 0)) for r in rows) / max(1, n_tot)

        entry: Dict[str, Any] = {
            "source_dir": source_by_method[m],
            "count": n_tot,
            "micro_acc_pct": round(100.0 * n_ok / max(1, n_tot), 2),
            "macro_acc_pct": macro_acc,
            "avg_gen_tokens": round(avg_gen, 1),
            "avg_probe_tokens": round(avg_prb, 1),
            "avg_total_tokens": round(avg_gen + avg_prb, 1),
            "early_halt_count": sum(1 for r in rows if str(r.get("halt_reason", "")).startswith("early_halt")),
            "wall_sec": round(times_by_method.get(m, 0.0), 1),
            "by_benchmark": by_b,
        }

        if cot_map and len(cot_map) == n_tot and m != "CoT":
            uids = sorted(u for u in rmap.keys() if u in cot_map)
            if len(uids) == n_tot:
                t_vec = [1 if rmap[u]["correct"] else 0 for u in uids]
                c_vec = [1 if cot_map[u]["correct"] else 0 for u in uids]
                rescued = sum(1 for t, c in zip(t_vec, c_vec) if t == 1 and c == 0)
                broken = sum(1 for t, c in zip(t_vec, c_vec) if t == 0 and c == 1)
                ci_lo, ci_hi = paired_bootstrap_ci(t_vec, c_vec)
                per_b_vs: Dict[str, Any] = {}
                for b in present_b:
                    buids = [u for u in uids if rmap[u]["benchmark"] == b]
                    bt = [1 if rmap[u]["correct"] else 0 for u in buids]
                    bc = [1 if cot_map[u]["correct"] else 0 for u in buids]
                    br = sum(1 for t, c in zip(bt, bc) if t == 1 and c == 0)
                    bb_err = sum(1 for t, c in zip(bt, bc) if t == 0 and c == 1)
                    per_b_vs[b] = {
                        "rescued": br,
                        "broken": bb_err,
                        "net_items": br - bb_err,
                        "delta_pp": round(100.0 * (br - bb_err) / max(1, len(buids)), 2),
                        "mcnemar_p": mcnemar_exact_p(br, bb_err),
                    }
                entry["vs_CoT"] = {
                    "rescued": rescued,
                    "broken": broken,
                    "net_items": rescued - broken,
                    "delta_micro_pp": round(100.0 * (rescued - broken) / max(1, n_tot), 2),
                    "mcnemar_p": mcnemar_exact_p(rescued, broken),
                    "boot95_ci_pp": [ci_lo, ci_hi],
                    "by_benchmark": per_b_vs,
                }

        if item_by_uid:
            sub_domains: Dict[str, Dict[str, int]] = {}
            for u, r in rmap.items():
                if r["benchmark"] in ("ChemBench", "Compositional_Celebrities"):
                    sc = r.get("sub_config") or item_by_uid.get(u, {}).get("sub_config", "unknown")
                    d = sub_domains.setdefault(sc, {"ok": 0, "tot": 0})
                    d["tot"] += 1
                    if r["correct"]:
                        d["ok"] += 1
            if sub_domains:
                entry["sub_domains"] = {
                    k: {"ok": v["ok"], "tot": v["tot"], "acc_pct": round(100.0 * v["ok"] / max(1, v["tot"]), 2)}
                    for k, v in sorted(sub_domains.items())
                }

        report_methods[m] = entry

    best_ext_by_bench: Dict[str, Any] = {}
    for b in all_bench_order:
        best_acc = -1.0
        best_names: List[str] = []
        for ext_m in EXTERNAL_METHODS:
            if ext_m in report_methods and b in report_methods[ext_m]["by_benchmark"]:
                av = float(report_methods[ext_m]["by_benchmark"][b]["acc_pct"])
                if av > best_acc + 1e-9:
                    best_acc = av
                    best_names = [ext_m]
                elif abs(av - best_acc) <= 1e-9:
                    best_names.append(ext_m)
        if best_acc >= 0.0:
            best_ext_by_bench[b] = {"max_ext_acc_pct": best_acc, "leaders": best_names}

    vector_dominance: Dict[str, Dict[str, float]] = {}
    if "CDMCR_Full" in report_methods and best_ext_by_bench:
        cdm_b = report_methods["CDMCR_Full"]["by_benchmark"]
        vector_dominance["CDMCR_Full"] = {
            b: round(float(cdm_b[b]["acc_pct"]) - float(best_ext_by_bench[b]["max_ext_acc_pct"]), 2)
            for b in cdm_b
            if b in best_ext_by_bench
        }

    out = {
        "results_dir": res_dir,
        "baseline_dir": baseline_dir,
        "completed_methods": len(report_methods),
        "best_external_by_benchmark": best_ext_by_bench,
        "vector_dominance_delta_pp": vector_dominance,
        "methods": report_methods,
    }
    os.makedirs(res_dir, exist_ok=True)
    out_p = os.path.join(res_dir, "statistical_analysis_cdmcr.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconcile CDMCR_Full results against completed external baselines")
    ap.add_argument("--results_dir", "--res_dir", "--out_dir", dest="results_dir", type=str, required=True)
    ap.add_argument("--baseline_dir", type=str, default=None)
    ap.add_argument("--manifest_path", type=str, default=None)
    args = ap.parse_args()

    rep = analyze_reconciled(args.results_dir, args.baseline_dir, args.manifest_path)
    print(f"=== Reconciled Methods ({args.results_dir}): {rep['completed_methods']} ===", flush=True)
    for m, d in rep["methods"].items():
        bb = d["by_benchmark"]
        b_parts = " | ".join(f"{bk}={bv['acc_pct']:5.2f}%({bv['avg_total_tokens']:5.1f}t)" for bk, bv in bb.items())
        vc = d.get("vs_CoT", {})
        p_str = f" | vsCoT={vc.get('delta_micro_pp', 0.0):+.2f}pp (p={vc.get('mcnemar_p', 1.0):.4g})" if vc else ""
        print(
            f"{m:19s} ({d['count']:4d}) | Micro={d['micro_acc_pct']:5.2f}% | Macro={d['macro_acc_pct']:5.2f}% | "
            f"TotTok={d['avg_total_tokens']:5.1f} (g={d['avg_gen_tokens']:.1f}+p={d['avg_probe_tokens']:.1f}) | "
            f"{b_parts}{p_str}",
            flush=True,
        )
    if rep.get("vector_dominance_delta_pp", {}).get("CDMCR_Full"):
        vd = rep["vector_dominance_delta_pp"]["CDMCR_Full"]
        vd_s = " | ".join(f"{b}={v:+.2f}pp" for b, v in vd.items())
        print(f"[CDMCR_Full Vector Dominance vs max_ext]: {vd_s}", flush=True)


if __name__ == "__main__":
    main()
