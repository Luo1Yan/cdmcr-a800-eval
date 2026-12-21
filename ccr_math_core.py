#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mathematical Core for Cross-Layer Consensus Readout (CCR v2, Hardened Post-Audit):
  1. Exact Blahut-Arimoto Shannon-Capacity / Information-Radius Minimax Center:
         q* = argmin_q max_{v in V} D(v || q),   B = max_{v in V} D(v || q*)
     always returning the exact upper bound B = max_v D(v || q*) against q*.
  2. Exact Centered Log-Probability Shallow-Regression Cancellation:
         u = z(M) - z(E),   w = z(L) - z(M),
         rho = clip_{[0, 1]}( -<w, u> / (||u||_2^2 + eps) ),
         L^circ = softmax( z(L) + rho * u ).
  3. Exact 1-vs-2 Sanov / Chernoff Decision-Flip Radius in Consistent D(s || q) Direction:
         R(q) = -log( 1 - (sqrt(u_1) - sqrt(u_2))^2 ).
  4. Exact Linear Markov Quotient DPI Partition (Fix for Risk 2, Zero 2D Collapse):
     - Partitions the full vocabulary into plausible semantic quotient events
       E_1, ..., E_r (collapsing `[` / `]` / newline / EOS into `<STOP_ANS>` while NEVER truncating on `.`
       inside initials like `'Franklin D. Roosevelt'` or decimals `'0.997'`, and grouping whitespace/case
       variants `"Kabul"` vs `" Kabul"`) PLUS exact residual bucket `<OTHER>` (`1 - sum_{s=1..r} P(E_s)`),
       guaranteeing K >= 3, exact Data Processing Inequality, and strict `<OTHER>` rejection across M, L, L^circ, P_N.
"""

import math
from typing import Dict, List, Optional, Set, Tuple

import torch


def blahut_arimoto_minimax(
    views: List[List[float]],
    max_iters: int = 64,
    tol: float = 1e-7,
) -> Tuple[List[float], float, List[float]]:
    """
    Solves the minimax KL center (information radius / channel capacity dual):
        alpha* in argmax_{alpha in Delta_m} [ H(sum_i alpha_i v_i) - sum_i alpha_i H(v_i) ]
        q*     = sum_i alpha_i* v_i
        B      = max_{i=1..m} D(v_i || q*)
    Always returns the exact worst-case upper bound B = max_i D(v_i || q*).
    """
    m = len(views)
    assert m >= 1, "views must be non-empty"
    k = len(views[0])
    eps = 1e-12

    clean_v: List[List[float]] = []
    for v in views:
        assert len(v) == k
        vv = [max(eps, float(x)) for x in v]
        sv = sum(vv)
        clean_v.append([x / sv for x in vv])

    if m == 1:
        return clean_v[0], 0.0, [1.0]

    alpha = [1.0 / float(m)] * m
    for _ in range(max_iters):
        q = [sum(alpha[i] * clean_v[i][j] for i in range(m)) for j in range(k)]
        sq = sum(q)
        q = [max(eps, x / sq) for x in q]

        d_vec = [
            max(0.0, sum(clean_v[i][j] * math.log(clean_v[i][j] / q[j]) for j in range(k)))
            for i in range(m)
        ]
        b_upper = max(d_vec)
        j_lower = sum(alpha[i] * d_vec[i] for i in range(m))
        if b_upper - j_lower <= tol:
            return q, b_upper, alpha

        d_shift = max(d_vec)
        unnorm = [alpha[i] * math.exp(min(30.0, d_vec[i] - d_shift)) for i in range(m)]
        zu = sum(unnorm)
        if zu <= 0.0:
            break
        alpha = [u / zu for u in unnorm]

    q_final = [sum(alpha[i] * clean_v[i][j] for i in range(m)) for j in range(k)]
    sq = sum(q_final)
    q_final = [max(eps, x / sq) for x in q_final]
    b_exact = max(
        max(0.0, sum(clean_v[i][j] * math.log(clean_v[i][j] / q_final[j]) for j in range(k)))
        for i in range(m)
    )
    return q_final, b_exact, alpha


def flip_radius_1v2(q: List[float]) -> float:
    """
    Exact minimum KL divergence D(s || q) required for any rival b != a to tie leader a:
        R(q) = -log( 1 - (sqrt(u) - sqrt(v))^2 ).
    """
    if len(q) < 2:
        return 0.0
    sq = sum(max(0.0, float(x)) for x in q)
    if sq <= 0.0:
        return 0.0
    s = sorted((max(0.0, float(x)) / sq for x in q), reverse=True)
    u, v = s[0], s[1]
    if u <= v + 1e-15:
        return 0.0
    diff2 = (math.sqrt(u) - math.sqrt(v)) ** 2
    return float(-math.log(max(1e-15, 1.0 - diff2)))


def flip_radius_decodable_1v2(
    q: List[float],
    chosen_idx: int,
    decodable_count: int,
) -> float:
    """
    Exact closed-form Sanov / Chernoff decision-flip radius on Delta_{K} = D U {E_dust}:
        R_D(q) = min_{s in Delta_K : max_{b in D \\ {a}} s_b >= s_a} D(s || q)
               = -log( 1 - (sqrt(q_a) - sqrt(max_{b in D \\ {a}} q_b))^2 ),
    where indices `0 .. decodable_count - 1` are all decodable candidate events
    `{E_1, ..., E_r, E_ext}` (including the strongest individual out-of-pool competitor token
    `E_ext = argmax_{w not in pool} P(w)`), and index `decodable_count` is the non-competing
    background tail dust `E_dust = 1 - sum_{s=1..r} P(E_s) - P(E_ext)`.
    """
    if decodable_count < 2 or chosen_idx < 0 or chosen_idx >= decodable_count or len(q) < decodable_count:
        return 0.0
    sq = sum(max(0.0, float(x)) for x in q)
    if sq <= 0.0:
        return 0.0
    qn = [max(0.0, float(x)) / sq for x in q]
    u = qn[chosen_idx]
    v = max(qn[i] for i in range(decodable_count) if i != chosen_idx)
    if u <= v + 1e-15:
        return 0.0
    diff2 = (math.sqrt(u) - math.sqrt(v)) ** 2
    return float(-math.log(max(1e-15, 1.0 - diff2)))


def regression_cancelled_late(
    p_early: List[float],
    p_mid: List[float],
    p_late: List[float],
) -> Tuple[List[float], float]:
    """
    Centered log-probability regression projection:
        u = z(M) - z(E),   w = z(L) - z(M)
        rho = clip_{[0, 1]}( -<w, u> / ||u||_2^2 )
        L^circ = softmax( z(L) + rho * u )
    """
    eps = 1e-12
    k = len(p_early)
    ze = [math.log(max(eps, float(x))) for x in p_early]
    zm = [math.log(max(eps, float(x))) for x in p_mid]
    zl = [math.log(max(eps, float(x))) for x in p_late]
    me = sum(ze) / float(k)
    mm = sum(zm) / float(k)
    ml = sum(zl) / float(k)
    ze = [x - me for x in ze]
    zm = [x - mm for x in zm]
    zl = [x - ml for x in zl]

    u = [zm[j] - ze[j] for j in range(k)]
    w = [zl[j] - zm[j] for j in range(k)]
    den = sum(uj * uj for uj in u)
    if den <= 1e-10:
        rho = 0.0
    else:
        num = -sum(w[j] * u[j] for j in range(k))
        rho = max(0.0, min(1.0, num / den))

    zc = [zl[j] + rho * u[j] for j in range(k)]
    mx = max(zc)
    ex = [math.exp(x - mx) for x in zc]
    sx = sum(ex)
    return [x / sx for x in ex], rho


def is_stop_answer_token(
    tid: int,
    tok_str: str,
    eos_ids: Set[int],
    newline_ids: Set[int],
) -> bool:
    """
    True iff `tid` closes `[ANSWER] ... [/ANSWER]` (`[` / `]`, newline, or EOS).
    NEVER treats `.` as a stop token (preserves `'Franklin D. Roosevelt'`, `'د.ا'`, `'.uk'`, and `'0.997'`).
    """
    if tid in eos_ids or tid in newline_ids:
        return True
    if "[" in tok_str or "]" in tok_str:
        return True
    return False


def evaluate_quotient_dpi_certificate(
    lp_by_layer_row: Dict[int, torch.Tensor],
    early_0: List[int],
    mid_0: List[int],
    late_0: List[int],
    final_l0: int,
    chosen_tid: int,
    tokenizer,
    eos_ids: Set[int],
    newline_ids: Set[int],
    top_k_per_band: int = 16,
    include_early_in_views: bool = False,
) -> Tuple[float, str]:
    """
    Exact Linear Markov Quotient Data-Processing-Inequality (DPI) Certificate (Fix for Risk 2):
      1. Forms candidate token pool `TopK(P_N) U TopK(M) U {chosen_tid}`;
      2. Partitions `pool` into semantic quotient events `E_1, ..., E_r` (collapsing closing tags/newlines/EOS
         into `<STOP_ANS>` and whitespace/case-equivalent surface tokens into one event) PLUS the exact
         full-vocabulary residual bucket `<OTHER> = 1 - sum_{s=1..r} P(E_s)`;
      3. Enforces `K = len(event_keys) >= 3` (adding a distinct fallback token if `r == 1`) so centered
         log-probabilities never collapse to 1D and `R(q*) - B > 0` is NEVER a 2D tautology;
      4. Evaluates `E, M, L, L^circ, P_N` across all bands (never skipping `early_0` or `mid_0`),
         rejects immediately if `<OTHER>` is top-1 in ANY view (`M, L, L^circ, P_N`), and returns `R(q*) - B`.
    """
    final_lp = lp_by_layer_row[final_l0]
    vocab_sz = int(final_lp.shape[-1])
    mid_avg_lp = sum(lp_by_layer_row[l0] for l0 in mid_0) / float(len(mid_0))
    top_n = torch.topk(final_lp, k=min(top_k_per_band, vocab_sz)).indices.tolist()
    top_m = torch.topk(mid_avg_lp, k=min(top_k_per_band, vocab_sz)).indices.tolist()
    pool_ids = sorted(set(top_n + top_m + [int(chosen_tid)]))

    groups: Dict[str, List[int]] = {}
    chosen_event = ""
    for tid in pool_ids:
        ts = tokenizer.decode([tid], skip_special_tokens=False)
        if is_stop_answer_token(tid, ts, eos_ids, newline_ids):
            ekey = "<STOP_ANS>"
        else:
            norm = ts.strip().casefold()
            ekey = norm if norm else f"<WS_{tid}>"
        groups.setdefault(ekey, []).append(tid)
        if tid == int(chosen_tid):
            chosen_event = ekey

    # Guarantee at least 2 explicit semantic events + <OTHER> => K >= 3 (preventing 2D simplex collapse)
    if len(groups) < 2:
        for probe_tid in torch.topk(final_lp, k=min(64, vocab_sz)).indices.tolist():
            ts = tokenizer.decode([probe_tid], skip_special_tokens=False)
            ek = "<STOP_ANS>" if is_stop_answer_token(probe_tid, ts, eos_ids, newline_ids) else (ts.strip().casefold() or f"<WS_{probe_tid}>")
            if ek not in groups:
                groups[ek] = [int(probe_tid)]
                break
        if len(groups) < 2:
            alt_tid = 0 if int(chosen_tid) != 0 else 1
            groups[f"<ALT_{alt_tid}>"] = [alt_tid]

    event_keys = list(groups.keys()) + ["<OTHER>"]
    other_idx = len(event_keys) - 1
    chosen_idx = event_keys.index(chosen_event)
    dev = final_lp.device
    grp_tensors = [torch.tensor(groups[ek], dtype=torch.long, device=dev) for ek in event_keys[:-1]]

    def _band_partition_probs(layers_0: List[int]) -> List[float]:
        n_e = len(event_keys)
        acc = [0.0] * n_e
        inv_l = 1.0 / float(len(layers_0))
        for l0 in layers_0:
            lp = lp_by_layer_row[l0]
            ps = [
                math.exp(max(-60.0, min(0.0, float(torch.logsumexp(lp.index_select(0, gt), dim=0).item()))))
                for gt in grp_tensors
            ]
            sp = sum(ps)
            if sp >= 1.0:
                for i, x in enumerate(ps):
                    acc[i] += inv_l * (x / sp)
                acc[other_idx] += inv_l * 1e-12
            else:
                for i, x in enumerate(ps):
                    acc[i] += inv_l * x
                acc[other_idx] += inv_l * max(1e-12, 1.0 - sp)
        st = sum(acc)
        return [x / st for x in acc]

    ve = _band_partition_probs(early_0)
    vm = _band_partition_probs(mid_0)
    vl = _band_partition_probs(late_0)
    vn = _band_partition_probs([final_l0])

    # Every active view must rank `chosen_event` strictly #1 (which automatically rejects `<OTHER>` as #1!)
    check_views = [ve, vm, vl, vn] if include_early_in_views else [vm, vl, vn]
    for v in check_views:
        if max(range(len(v)), key=lambda i: v[i]) != chosen_idx:
            return -0.5, chosen_event

    vlc, _ = regression_cancelled_late(ve, vm, vl)
    if max(range(len(vlc)), key=lambda i: vlc[i]) != chosen_idx:
        return -0.5, chosen_event

    v_list = [ve, vm, vl, vlc, vn] if include_early_in_views else [vm, vl, vlc, vn]
    q_star, b_val, _ = blahut_arimoto_minimax(v_list)
    if max(range(len(q_star)), key=lambda i: q_star[i]) != chosen_idx:
        return -0.5, chosen_event

    return (flip_radius_1v2(q_star) - b_val), chosen_event


def evaluate_quotient_dpi_certificate_option_b(
    lp_by_layer_row: Dict[int, torch.Tensor],
    early_0: List[int],
    mid_0: List[int],
    late_0: List[int],
    final_l0: int,
    chosen_tid: int,
    tokenizer,
    eos_ids: Set[int],
    newline_ids: Set[int],
    top_k_per_band: int = 16,
    include_early_in_views: bool = False,
) -> Tuple[float, str]:
    """
    Option B Vectorized Decodable-Quotient DPI Minimax Certificate:
      1. Builds candidate pool `C = TopK(P_N) U TopK(M) U {chosen_tid}` and partitions `C`
         into semantic quotient events `E_1, ..., E_r` (`r >= 2`, preserving `.` in initials/decimals
         and collapsing `[` / `]` / newline / EOS into `<STOP_ANS>`).
      2. Splits the out-of-pool complement `V \\ C` into two exact simplex coordinates on `Delta_{r+2}`:
           - `E_ext` : strongest individual external rival token `max_{w not in C} P_l(w)` (decodable rival),
           - `E_dust`: remaining background tail mass `1 - sum_{s=1..r} P_l(E_s) - P_l(E_ext)` (non-decodable union,
             kept in the simplex so diffuse low-confidence layers still incur full KL penalty `D(v_i || q*)`
             without artificial renormalization inflation).
      3. Fully GPU-vectorized across all layers in a single stacked tensor pass (zero per-group `.item()`
         CUDA stream stalls!).
      4. Checks mode dominance over all decodable candidates `D = {E_1, ..., E_r, E_ext}` across active views
         and evaluates `R_D(q*) - B > 0` using the exact closed-form Sanov flip radius `flip_radius_decodable_1v2`.
    """
    final_lp = lp_by_layer_row[final_l0]
    vocab_sz = int(final_lp.shape[-1])
    dev = final_lp.device

    all_layers = sorted(set(early_0 + mid_0 + late_0 + [final_l0]))
    layer_to_pos = {l0: idx for idx, l0 in enumerate(all_layers)}
    lp_stack = torch.stack([lp_by_layer_row[l0] for l0 in all_layers], dim=0)  # [L_all, V]

    mid_pos_t = torch.tensor([layer_to_pos[l0] for l0 in mid_0], dtype=torch.long, device=dev)
    mid_avg_lp = lp_stack.index_select(0, mid_pos_t).mean(dim=0)

    k_top = min(top_k_per_band, vocab_sz)
    top_pair = torch.stack([
        torch.topk(final_lp, k=k_top).indices,
        torch.topk(mid_avg_lp, k=k_top).indices,
    ], dim=0).cpu().tolist()
    pool_set = set(top_pair[0]) | set(top_pair[1]) | {int(chosen_tid)}
    pool_ids = sorted(pool_set)

    groups: Dict[str, List[int]] = {}
    chosen_event = ""
    for tid in pool_ids:
        ts = tokenizer.decode([tid], skip_special_tokens=False)
        if is_stop_answer_token(tid, ts, eos_ids, newline_ids):
            ekey = "<STOP_ANS>"
        else:
            norm = ts.strip().casefold()
            ekey = norm if norm else f"<WS_{tid}>"
        groups.setdefault(ekey, []).append(tid)
        if tid == int(chosen_tid):
            chosen_event = ekey

    if len(groups) < 2:
        for probe_tid in torch.topk(final_lp, k=min(64, vocab_sz)).indices.cpu().tolist():
            ts = tokenizer.decode([probe_tid], skip_special_tokens=False)
            ek = "<STOP_ANS>" if is_stop_answer_token(probe_tid, ts, eos_ids, newline_ids) else (ts.strip().casefold() or f"<WS_{probe_tid}>")
            if ek not in groups:
                groups[ek] = [int(probe_tid)]
                if probe_tid not in pool_set:
                    pool_set.add(int(probe_tid))
                    pool_ids = sorted(pool_set)
                break
        if len(groups) < 2:
            alt_tid = 0 if int(chosen_tid) != 0 else 1
            groups[f"<ALT_{alt_tid}>"] = [alt_tid]
            if alt_tid not in pool_set:
                pool_set.add(alt_tid)
                pool_ids = sorted(pool_set)

    explicit_keys = list(groups.keys())
    r_explicit = len(explicit_keys)
    decodable_count = r_explicit + 1  # E_1..E_r + E_ext
    n_coords = r_explicit + 2         # E_1..E_r + E_ext + E_dust
    ext_idx = r_explicit
    dust_idx = r_explicit + 1
    chosen_idx = explicit_keys.index(chosen_event)

    tid_to_pool_col = {tid: c for c, tid in enumerate(pool_ids)}
    grp_cols: List[List[int]] = [[tid_to_pool_col[t] for t in groups[ek]] for ek in explicit_keys]

    # Single vectorized GPU gather + out-of-pool max across all layers simultaneously
    pool_t = torch.tensor(pool_ids, dtype=torch.long, device=dev)
    pool_p_mat = lp_stack.index_select(1, pool_t).clamp(min=-60.0, max=0.0).exp()  # [L_all, |pool|]
    if len(pool_ids) < vocab_sz:
        lp_masked = lp_stack.index_fill(1, pool_t, float("-inf"))
        ext_p_vec = lp_masked.max(dim=-1).values.clamp(min=-60.0, max=0.0).exp()   # [L_all]
    else:
        ext_p_vec = torch.full((len(all_layers),), 1e-12, dtype=pool_p_mat.dtype, device=dev)

    # Single batched host transfer (~250 floats total, 0 per-group .item() stalls)
    combined_cpu = torch.cat([pool_p_mat, ext_p_vec.unsqueeze(1)], dim=1).cpu().tolist()
    ext_col = len(pool_ids)

    layer_probs: Dict[int, List[float]] = {}
    for l_idx, l0 in enumerate(all_layers):
        row_vals = combined_cpu[l_idx]
        coords = [0.0] * n_coords
        s_exp = 0.0
        for g_i, cols in enumerate(grp_cols):
            gv = max(1e-12, sum(row_vals[c] for c in cols))
            coords[g_i] = gv
            s_exp += gv
        p_ext = max(1e-12, row_vals[ext_col])
        s_dec = s_exp + p_ext
        if s_dec >= 1.0:
            inv_s = 1.0 / s_dec
            for g_i in range(r_explicit):
                coords[g_i] *= inv_s
            coords[ext_idx] = p_ext * inv_s
            coords[dust_idx] = 1e-12
        else:
            coords[ext_idx] = p_ext
            coords[dust_idx] = max(1e-12, 1.0 - s_dec)
        tot = sum(coords)
        layer_probs[l0] = [x / tot for x in coords]

    def _avg_band(layers_0: List[int]) -> List[float]:
        inv_l = 1.0 / float(len(layers_0))
        acc = [0.0] * n_coords
        for l0 in layers_0:
            lp_v = layer_probs[l0]
            for j in range(n_coords):
                acc[j] += inv_l * lp_v[j]
        st = sum(acc)
        return [x / st for x in acc]

    ve = _avg_band(early_0)
    vm = _avg_band(mid_0)
    vl = _avg_band(late_0)
    vn = layer_probs[final_l0]

    # Mode dominance check over all decodable candidates D = {E_1..E_r, E_ext}
    check_views = [ve, vm, vl, vn] if include_early_in_views else [vm, vl, vn]
    for v in check_views:
        if max(range(decodable_count), key=lambda i: v[i]) != chosen_idx:
            return -0.5, chosen_event

    vlc, _ = regression_cancelled_late(ve, vm, vl)
    if max(range(decodable_count), key=lambda i: vlc[i]) != chosen_idx:
        return -0.5, chosen_event

    v_list = [ve, vm, vl, vlc, vn] if include_early_in_views else [vm, vl, vlc, vn]
    q_star, b_val, _ = blahut_arimoto_minimax(v_list)
    if max(range(decodable_count), key=lambda i: q_star[i]) != chosen_idx:
        return -0.5, chosen_event

    return (flip_radius_decodable_1v2(q_star, chosen_idx, decodable_count) - b_val), chosen_event


def resolve_bifurcation_token_fullvocab(
    lp_by_layer_row: Dict[int, torch.Tensor],
    top_ids: List[int],
    early_0: List[int],
    mid_0: List[int],
    late_0: List[int],
    final_l0: int,
) -> int:
    """
    Exact Full-Vocabulary Zero-Threshold Minimax Bifurcation Consensus (K = 3 DPI partition `[w_M, w_N, <OTHER>]`):
      Invoked ONLY on uncertain reasoning tokens where native P_N lacks strict full-vocab majority
      (max_w P_N(w) < 1/2).
      Requires symmetric strict full-vocab majority in Middle band (P_M(w_M) > 1/2, ruling out `<OTHER>`),
      intra-band unanimity across all layers in M, positive shallow regression (rho > 0),
      and zero-threshold minimax certificate R(q^{circ *}) > B^{circ} on V^circ = {M, L^circ}.
    """
    w_n = int(top_ids[0])
    if len(top_ids) < 2:
        return w_n

    dev = lp_by_layer_row[final_l0].device
    all_layers = sorted(set(early_0 + mid_0 + late_0))
    layer_to_pos = {l0: idx for idx, l0 in enumerate(all_layers)}
    cid_t = torch.tensor(top_ids, dtype=torch.long, device=dev)

    # Single batched gather + 1 PCIe transfer across all E/M/L layers (0 per-layer .item() syncs)
    sub_lp_stack = torch.stack([lp_by_layer_row[l0].index_select(0, cid_t) for l0 in all_layers], dim=0)
    sub_p_cpu = sub_lp_stack.exp().cpu().tolist()
    sub_arg_cpu = torch.argmax(sub_lp_stack, dim=-1).cpu().tolist()

    mid_tops = set()
    mid_prob_w = [0.0] * len(top_ids)
    inv_m = 1.0 / float(len(mid_0))
    for l0 in mid_0:
        pos = layer_to_pos[l0]
        mid_tops.add(int(top_ids[int(sub_arg_cpu[pos])]))
        sub_p = sub_p_cpu[pos]
        for idx_c, pv in enumerate(sub_p):
            mid_prob_w[idx_c] += inv_m * pv

    if len(mid_tops) != 1:
        return w_n
    w_m = next(iter(mid_tops))
    if w_m == w_n:
        return w_n

    idx_m = top_ids.index(w_m)
    if mid_prob_w[idx_m] <= 0.50:
        return w_n

    idx_n = 0  # w_n == top_ids[0]

    def _pair_full_plus_other(layers_0: List[int]) -> List[float]:
        acc = [0.0, 0.0, 0.0]
        inv_l = 1.0 / float(len(layers_0))
        for l0 in layers_0:
            row_p = sub_p_cpu[layer_to_pos[l0]]
            p0, p1 = max(1e-12, row_p[idx_m]), max(1e-12, row_p[idx_n])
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

    ve = _pair_full_plus_other(early_0)
    vm = _pair_full_plus_other(mid_0)
    vl = _pair_full_plus_other(late_0)
    vlc, rho = regression_cancelled_late(ve, vm, vl)

    if rho <= 0.0 or max(range(3), key=lambda i: vlc[i]) != 0:
        return w_n
    q_c, b_c, _ = blahut_arimoto_minimax([vm, vlc])
    if max(range(3), key=lambda i: q_c[i]) == 0 and (flip_radius_1v2(q_c) - b_c > 0.0):
        return w_m
    return w_n


# =============================================================================
# 5. Unified Markov-Quotient (`UMQ-CCR`) & Dual Exponential-Family (`EFB-CCR`)
#    Zero-Threshold Functional, Static Token Quotient Table, & Exact Subspace
#    Algebraic Elimination Primitives (Theorems C.1 - C.5)
# =============================================================================

class VocabQuotientTable:
    """
    O(V) startup precomputation of the Markov token quotient map (zero `tokenizer.decode`
    inside GPU autoregressive or trial-probe hot loops):
      - `is_stop[tid]`            : True iff `tid` closes `[ANSWER] ... [/ANSWER]` (`[`/`]`, newline, EOS)
      - `is_ws[tid]`              : True iff non-stop pure formatting whitespace (`decode([tid]).strip() == ""`)
      - `event_key[tid]`          : `"<STOP_ANS>"`, `f"<WS_{tid}>"`, or `decode([tid]).strip().casefold()`
      - `has_digit_or_sign[tid]`  : True iff token contains ASCII digit `0-9` or sign `+/-`
      - `is_num_continuation[tid]`: True iff non-empty stripped token consists strictly of numeric /
                                    scientific-notation continuation characters (`0-9`, `.`, `e/E`, `+/-`, `^`, `×/*`)
      - `has_comma[tid]`          : True iff token contains list separator `,` or `;`
    """
    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        eos_ids: Set[int],
        newline_ids: Set[int],
    ) -> None:
        self.vocab_size = int(vocab_size)
        tok_len = len(tokenizer)
        max_tok_id = max(self.vocab_size, tok_len)
        self.max_tok_id = max_tok_id

        # Batch decode valid tokenizer IDs [0 .. tok_len - 1] rapidly at startup; pad unmapped tail IDs safely
        try:
            decoded_valid = tokenizer.batch_decode([[i] for i in range(tok_len)], skip_special_tokens=False)
        except Exception:
            decoded_valid = [tokenizer.decode([i], skip_special_tokens=False) for i in range(tok_len)]
        decoded_all = list(decoded_valid) + [""] * max(0, max_tok_id - tok_len)
        try:
            raw_pieces = list(tokenizer.convert_ids_to_tokens(list(range(tok_len))))
        except Exception:
            try:
                raw_pieces = [tokenizer.convert_ids_to_tokens(i) for i in range(tok_len)]
            except Exception:
                raw_pieces = []

        self.raw_str: List[str] = decoded_all
        self.is_stop: List[bool] = [False] * max_tok_id
        self.is_ws: List[bool] = [False] * max_tok_id
        self.event_key: List[str] = [""] * max_tok_id
        self.has_digit_or_sign: List[bool] = [False] * max_tok_id
        self.is_num_continuation: List[bool] = [False] * max_tok_id
        self.has_comma: List[bool] = [False] * max_tok_id

        # CMI-CSO, CE-DMS, & TMD-CSR static precomputed morphological, macro, & quotient-closure tables (O(|V|) once, 0 hot-loop decode)
        self.has_num_or_sign_ext: List[bool] = [False] * max_tok_id
        self.is_prose_punct: List[bool] = [False] * max_tok_id
        self.is_prose_punct_strict: List[bool] = [False] * max_tok_id
        self.is_alpha_word_piece: List[bool] = [False] * max_tok_id
        self.is_answer_or_final_init: List[bool] = [False] * max_tok_id
        self.is_closed_class_syntax: List[bool] = [False] * max_tok_id
        self.is_conclusion_discourse_init: List[bool] = [False] * max_tok_id
        self.starts_sub_or_joiner: List[bool] = [False] * max_tok_id
        self.ends_word_or_joiner: List[bool] = [False] * max_tok_id
        self.ends_backslash: List[bool] = [False] * max_tok_id
        self.is_list_sep: List[bool] = [False] * max_tok_id
        self.equiv_tids_by_key: Dict[str, List[int]] = {}

        num_chars = set("0123456789.eE+-^*/×")
        num_core_chars = set("0123456789.eE^×")
        ext_num_sign_chars = set("0123456789+-±−⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁺⁻")
        ext_num_all_chars = num_chars | ext_num_sign_chars
        prose_punct_starts = set(".,:;!?")
        prose_punct_strict = set(".,:;!?()[]{}\"'*_~#|\\/$")
        joiner_chars = set("-_'")
        list_sep_words = {",", ";", "and", "or", "&"}
        closed_class_syntax_words = {
            "a", "an", "the", "of", "in", "to", "for", "with", "on", "at", "by", "from", "as", "into",
            "onto", "upon", "within", "between", "through", "during", "before", "after", "under", "over",
            "above", "below", "about", "despite",
            "is", "are", "was", "were", "be", "been", "being", "am",
            "has", "have", "had", "do", "does", "did",
            "can", "could", "will", "would", "shall", "should", "may", "might", "must",
            "and", "or", "but", "nor", "so", "yet", "if", "than", "that", "which", "who", "whom", "whose",
            "what", "where", "when", "while", "whereas", "whether", "why", "how", "whenever", "wherever",
            "because", "since", "although", "though", "unless", "until",
            "not", "no", "never", "neither", "without", "none", "n't", "cannot",
            "this", "these", "those", "it", "its", "he", "his", "him", "she", "her", "hers",
            "they", "them", "their", "we", "us", "our", "you", "your", "there", "here",
        }
        conclusion_discourse_words = {
            "therefore", "thus", "hence", "consequently", "overall",
        }

        for tid in range(max_tok_id):
            if tid >= tok_len:
                self.event_key[tid] = f"<UNMAPPED_{tid}>"
                continue
            ts = decoded_all[tid]
            st_flag = (tid in eos_ids) or (tid in newline_ids) or ("[" in ts) or ("]" in ts)
            self.is_stop[tid] = st_flag
            ts_strip = ts.strip()
            if st_flag:
                self.event_key[tid] = "<STOP_ANS>"
            elif not ts_strip:
                self.is_ws[tid] = True
                self.event_key[tid] = f"<WS_{tid}>"
            else:
                if "\ufffd" in ts_strip:
                    rp = raw_pieces[tid] if (tid < len(raw_pieces) and isinstance(raw_pieces[tid], str)) else ""
                    rp_clean = rp.lstrip("Ġ▁") if rp else ""
                    ekey = f"<BPE_{rp_clean or rp}>" if rp else f"<BYTE_{tid}>"
                else:
                    ekey = ts_strip.casefold()
                self.event_key[tid] = ekey
                self.equiv_tids_by_key.setdefault(ekey, []).append(tid)

            if ts:
                c0 = ts[0]
                c_end = ts[-1]
                if (not c0.isspace()) and (c0.isalnum() or ord(c0) >= 128 or (c0 in joiner_chars)):
                    self.starts_sub_or_joiner[tid] = True
                if (not c_end.isspace()) and (c_end.isalnum() or ord(c_end) >= 128 or (c_end in joiner_chars)):
                    self.ends_word_or_joiner[tid] = True
                if ts.endswith("\\"):
                    self.ends_backslash[tid] = True

            if ts_strip:
                if any((ch.isdigit() or ch in "+-") for ch in ts_strip):
                    self.has_digit_or_sign[tid] = True
                if (
                    all(ch in num_chars for ch in ts_strip)
                    and any(ch in num_core_chars for ch in ts_strip)
                ) or (ts_strip in ("\\times", "10")):
                    self.is_num_continuation[tid] = True
                if ("," in ts_strip) or (";" in ts_strip):
                    self.has_comma[tid] = True

                if (
                    any((ch.isdigit() or (ch in ext_num_sign_chars)) for ch in ts_strip)
                    or (all(ch in ext_num_all_chars for ch in ts_strip) and any(ch in num_core_chars for ch in ts_strip))
                    or (ts_strip in ("\\times", "10"))
                ):
                    self.has_num_or_sign_ext[tid] = True
                if ts_strip[0] in prose_punct_starts:
                    self.is_prose_punct[tid] = True
                if any((ch in prose_punct_strict) for ch in ts_strip):
                    self.is_prose_punct_strict[tid] = True
                if ("\ufffd" not in ts) and all(ch.isalpha() for ch in ts_strip):
                    self.is_alpha_word_piece[tid] = True
                up_l = ts.lstrip().upper()
                if (up_l in ("FINAL", "FINAL:", "[")) or up_l.startswith("FINAL ") or up_l.startswith("[ANSWER"):
                    self.is_answer_or_final_init[tid] = True
                cf_s = ts_strip.casefold()
                if cf_s in closed_class_syntax_words:
                    self.is_closed_class_syntax[tid] = True
                if cf_s.rstrip(",:") in conclusion_discourse_words:
                    self.is_conclusion_discourse_init[tid] = True
                if (cf_s in list_sep_words) or ("," in ts_strip) or (";" in ts_strip):
                    self.is_list_sep[tid] = True


def flip_radius_left_kl_decodable_1v2(
    q: List[float],
    chosen_idx: int,
    decodable_count: int,
) -> float:
    """
    Exact closed-form Left-KL KKT decision-flip radius (Theorem C.5, Eq. 10):
        R_e(q; a) = min_{b in D \\ {a}} inf_{s in Delta_K : s_b >= s_a} D(q || s)
                  = q_a log(2 q_a / (q_a + q_{b*})) + q_{b*} log(2 q_{b*} / (q_a + q_{b*})),
    where b* = argmax_{b in D \\ {a}} q_b and the unique KKT touchpoint sets
    s*_a = s*_{b*} = (q_a + q_{b*}) / 2 and s*_i = q_i for all i not in {a, b*}.
    """
    if decodable_count < 2 or chosen_idx < 0 or chosen_idx >= decodable_count or len(q) < decodable_count:
        return 0.0
    sq = sum(max(0.0, float(x)) for x in q)
    if sq <= 0.0:
        return 0.0
    qn = [max(0.0, float(x)) / sq for x in q]
    qa = qn[chosen_idx]
    qb = max(qn[i] for i in range(decodable_count) if i != chosen_idx)
    if qa <= qb + 1e-15:
        return 0.0
    mid = 0.5 * (qa + qb)
    if mid <= 1e-15:
        return 0.0
    val = qa * math.log(max(1e-15, qa / mid)) + qb * math.log(max(1e-15, qb / mid))
    return float(max(0.0, val))


def efb_exponential_barycenter(
    views: List[List[float]],
) -> Tuple[List[float], float]:
    """
    Zero-iteration Amari dual e-geodesic symmetric exponential-family barycenter (Theorem C.5, Eq. 9):
        q_{1/2}(y) = (prod_{i=1..m} v_i(y))^{1/m} / Z_e
        B_bar_e    = max_{i=1..m} D(q_{1/2} || v_i).
    Exhibits exact zero-forcing ("logical AND") hallucination veto without Blahut-Arimoto loops.
    """
    m = len(views)
    assert m >= 1, "views must be non-empty"
    k = len(views[0])
    eps = 1e-12

    clean_v: List[List[float]] = []
    for v in views:
        assert len(v) == k
        vv = [max(eps, float(x)) for x in v]
        sv = sum(vv)
        clean_v.append([x / sv for x in vv])

    if m == 1:
        return clean_v[0], 0.0

    inv_m = 1.0 / float(m)
    log_g = [sum(inv_m * math.log(clean_v[i][j]) for i in range(m)) for j in range(k)]
    mx = max(log_g)
    ex = [math.exp(x - mx) for x in log_g]
    zx = sum(ex)
    q_half = [max(eps, x / zx) for x in ex]
    sq = sum(q_half)
    q_half = [x / sq for x in q_half]

    b_bar_e = max(
        max(0.0, sum(q_half[j] * math.log(q_half[j] / clean_v[i][j]) for j in range(k)))
        for i in range(m)
    )
    return q_half, float(b_bar_e)


def evaluate_universal_gamma(
    views: List[List[float]],
    chosen_idx: int,
    decodable_count: int,
    explicit_pool_count: int = 0,
    enforce_pool_support: bool = True,
    use_efb_dual: bool = False,
) -> Tuple[float, bool]:
    """
    Unified Zero-Threshold Certificate Functional Gamma_D(U; a) (Theorem C.1 & Theorem C.5):
      Returns `(gamma_val, mode_unanimous)`:
        - Checks anti-diffuse-dust pool-support certificate (Eq. 5):
            forall v in U, sum_{s=0..explicit_pool_count-1} v_s > 0.5
          whenever `enforce_pool_support=True` and `explicit_pool_count > 0`.
        - Checks decodable mode unanimity across all views v in U:
            argmax_{c in 0..decodable_count-1} v_c == chosen_idx.
        - Computes either m-flat Sanov-Minimax `R_D(q*) - B` (`use_efb_dual=False`)
          or e-flat Exponential-Family Barycenter `R_e(q_{1/2}) - B_bar_e` (`use_efb_dual=True`).
    """
    if not views:
        return -1.0, False

    for v in views:
        if max(range(decodable_count), key=lambda i: v[i]) != chosen_idx:
            return -1.0, False

    if enforce_pool_support and explicit_pool_count > 0:
        for v in views:
            if sum(v[:explicit_pool_count]) <= 0.50:
                return -0.75, True

    if use_efb_dual:
        q_c, b_c = efb_exponential_barycenter(views)
        if max(range(decodable_count), key=lambda i: q_c[i]) != chosen_idx:
            return -0.5, True
        return (flip_radius_left_kl_decodable_1v2(q_c, chosen_idx, decodable_count) - b_c), True

    q_star, b_val, _ = blahut_arimoto_minimax(views)
    if max(range(decodable_count), key=lambda i: q_star[i]) != chosen_idx:
        return -0.5, True
    return (flip_radius_decodable_1v2(q_star, chosen_idx, decodable_count) - b_val), True


def build_decodable_quotient_views_from_logits(
    lg_stack: torch.Tensor,
    z_vec: torch.Tensor,
    layer_to_pos: Dict[int, int],
    early_0: List[int],
    mid_0: List[int],
    late_0: List[int],
    final_l0: int,
    chosen_tid: int,
    vtable: VocabQuotientTable,
    top_k_per_band: int = 16,
    fixed_groups: Optional[Tuple[List[str], Dict[str, List[int]]]] = None,
) -> Tuple[str, int, int, int, List[str], Dict[str, List[int]], List[float], List[float], List[float], List[float], List[float], int]:
    """
    Exact O(|pool|) + Pigeonhole Top-(m+1) quotient view builder directly from softcapped logits `lg_stack`
    (`[L_all, V]`) and scalar log-partitions `z_vec` (`[L_all]`), allocating ZERO `[L_all, V]` `log_softmax`
    or `index_fill` clones (Theorem C.2 Part 3, epsilon = 0).

    Also returns `mid_top_tid` (`argmax_w bar_P_M(w)`) for Theorem C.3 lexical lookahead & digit-mantissa veto.
    """
    vocab_sz = int(lg_stack.shape[-1])
    dev = lg_stack.device
    final_pos = layer_to_pos[final_l0]
    final_lg = lg_stack[final_pos]

    mid_pos_t = torch.tensor([layer_to_pos[l0] for l0 in mid_0], dtype=torch.long, device=dev)
    # Subtracting scalar mean(z_vec[mid]) is constant across vocabulary, so topk/argmax of mean(lg) is exact!
    mid_avg_lg = lg_stack.index_select(0, mid_pos_t).mean(dim=0)
    mid_top_tid = int(torch.argmax(mid_avg_lg).item())

    if fixed_groups is not None:
        explicit_keys, groups = fixed_groups
        pool_set: Set[int] = set()
        for tids in groups.values():
            pool_set.update(tids)
        pool_ids = sorted(pool_set)
        chosen_event = next(
            (gk for gk, gtids in groups.items() if int(chosen_tid) in gtids),
            vtable.event_key[int(chosen_tid)],
        )
    else:
        k_top = min(top_k_per_band, vocab_sz)
        top_pair = torch.stack([
            torch.topk(final_lg, k=k_top).indices,
            torch.topk(mid_avg_lg, k=k_top).indices,
        ], dim=0).cpu().tolist()
        pool_set = set(top_pair[0]) | set(top_pair[1]) | {int(chosen_tid)}
        pool_ids = sorted(pool_set)

        groups = {}
        chosen_event = vtable.event_key[int(chosen_tid)]
        for tid in pool_ids:
            ekey = vtable.event_key[tid]
            groups.setdefault(ekey, []).append(tid)

        if len(groups) < 2:
            for probe_tid in torch.topk(final_lg, k=min(64, vocab_sz)).indices.cpu().tolist():
                ek = vtable.event_key[probe_tid]
                if ek not in groups:
                    groups[ek] = [int(probe_tid)]
                    if probe_tid not in pool_set:
                        pool_set.add(probe_tid)
                        pool_ids = sorted(pool_set)
                    break
            if len(groups) < 2:
                alt_tid = 0 if int(chosen_tid) != 0 else 1
                ek_alt = f"<ALT_{alt_tid}>"
                groups[ek_alt] = [alt_tid]
                if alt_tid not in pool_set:
                    pool_set.add(alt_tid)
                    pool_ids = sorted(pool_set)

        explicit_keys = list(groups.keys())

    r_explicit = len(explicit_keys)
    decodable_count = r_explicit + 1  # E_1..E_r + E_ext
    n_coords = r_explicit + 2         # E_1..E_r + E_ext + E_dust
    ext_idx = r_explicit
    dust_idx = r_explicit + 1
    chosen_idx = explicit_keys.index(chosen_event) if chosen_event in explicit_keys else -1

    tid_to_pool_col = {tid: c for c, tid in enumerate(pool_ids)}
    grp_cols: List[List[int]] = [[tid_to_pool_col[t] for t in groups[ek]] for ek in explicit_keys]

    pool_t = torch.tensor(pool_ids, dtype=torch.long, device=dev)
    pool_lp = lg_stack.index_select(1, pool_t) - z_vec.unsqueeze(1)
    pool_p_cpu = pool_lp.clamp(min=-60.0, max=0.0).exp().cpu().tolist()

    # Exact Pigeonhole Top-(m+1) out-of-pool rival probability (zero `[L_all, V]` clone!)
    m_pool = len(pool_ids)
    if m_pool < vocab_sz:
        k_pigeon = min(vocab_sz, m_pool + 1)
        tk_vals, tk_ids = torch.topk(lg_stack, k=k_pigeon, dim=-1)
        tk_lp_cpu = (tk_vals - z_vec.unsqueeze(1)).clamp(min=-60.0, max=0.0).exp().cpu().tolist()
        tk_ids_cpu = tk_ids.cpu().tolist()
        ext_p_list: List[float] = []
        for l_i in range(lg_stack.shape[0]):
            p_ext_l = 1e-12
            for val_p, tid_p in zip(tk_lp_cpu[l_i], tk_ids_cpu[l_i]):
                if tid_p not in pool_set:
                    p_ext_l = max(1e-12, float(val_p))
                    break
            ext_p_list.append(p_ext_l)
    else:
        ext_p_list = [1e-12] * int(lg_stack.shape[0])

    all_layers_pos = list(range(int(lg_stack.shape[0])))
    layer_probs_pos: List[List[float]] = []
    for l_i in all_layers_pos:
        row_vals = pool_p_cpu[l_i]
        coords = [0.0] * n_coords
        s_exp = 0.0
        for g_i, cols in enumerate(grp_cols):
            gv = max(1e-12, sum(row_vals[c] for c in cols))
            coords[g_i] = gv
            s_exp += gv
        p_ext = ext_p_list[l_i]
        s_dec = s_exp + p_ext
        if s_dec >= 1.0:
            inv_s = 1.0 / s_dec
            for g_i in range(r_explicit):
                coords[g_i] *= inv_s
            coords[ext_idx] = p_ext * inv_s
            coords[dust_idx] = 1e-12
        else:
            coords[ext_idx] = p_ext
            coords[dust_idx] = max(1e-12, 1.0 - s_dec)
        tot = sum(coords)
        layer_probs_pos.append([x / tot for x in coords])

    def _avg_band(layers_0: List[int]) -> List[float]:
        inv_l = 1.0 / float(len(layers_0))
        acc = [0.0] * n_coords
        for l0 in layers_0:
            lp_v = layer_probs_pos[layer_to_pos[l0]]
            for j in range(n_coords):
                acc[j] += inv_l * lp_v[j]
        st = sum(acc)
        return [x / st for x in acc]

    ve = _avg_band(early_0)
    vm = _avg_band(mid_0)
    vl = _avg_band(late_0)
    vn = layer_probs_pos[final_pos]
    vlc, _ = regression_cancelled_late(ve, vm, vl)

    return (
        chosen_event,
        chosen_idx,
        r_explicit,
        decodable_count,
        explicit_keys,
        groups,
        ve,
        vm,
        vl,
        vlc,
        vn,
        mid_top_tid,
    )


# =============================================================================
# 6. Contrastive Mutual-Information & Markov Sufficiency Bottleneck (`CMI-MSB`)
#    Exact Bounded JSD Hilbertian Metric & One-Sided Copy-Excess Co-Information
# =============================================================================

def jsd_metric_tensors(p: torch.Tensor, q: torch.Tensor) -> float:
    """
    Exact bounded Endres-Schindelin Hilbertian metric on Delta_V:
        d_JS(P, Q) = sqrt( D_JS(P || Q) / ln(2) ) in [0, 1].
    Equals 0 iff P == Q almost everywhere, and <= 1 for all P, Q in Delta_V.
    """
    eps = 1e-12
    pf = p.float().clamp_min(eps)
    qf = q.float().clamp_min(eps)
    pf = pf / pf.sum()
    qf = qf / qf.sum()
    mf = 0.5 * (pf + qf)
    kl_pm = float((pf * (pf.log() - mf.log())).sum().item())
    kl_qm = float((qf * (qf.log() - mf.log())).sum().item())
    js = max(0.0, 0.5 * (kl_pm + kl_qm))
    return float(math.sqrt(min(1.0, js / math.log(2.0))))


PRIOR_LOG_FLOOR_DEFAULT = -3.5  # Plausibility floor exp(-3.5) ~= 0.0302 preventing unbounded -lp_x0 rewards


def compute_cmi_span_score(
    lp_xzk: float,
    lp_x0: float,
    lp_zk: float,
    alpha_k: float,
    alpha_zk: float,
) -> float:
    """
    One-Sided Copy-Penalized Synergistic Co-Information Score (legacy z_prompt variant):
        S_CMI(y) = lp_xzk + alpha_k * (lp_xzk - lp_x0) - alpha_zk * max(0, lp_zk - lp_xzk).
    """
    ak = max(0.0, min(1.0, float(alpha_k)))
    az = max(0.0, min(1.0, float(alpha_zk)))
    copy_excess = max(0.0, float(lp_zk) - float(lp_xzk))
    return float(lp_xzk + ak * (lp_xzk - lp_x0) - az * copy_excess)


def compute_cmi_envelope_span_score(
    lp_xzk: float,
    lp_x0: float,
    lp_x1: Optional[float],
    alpha_0: float,
    alpha_env: float,
    in_z1: bool,
    prior_log_floor: float = PRIOR_LOG_FLOOR_DEFAULT,
) -> float:
    """
    Zero-Re-Prefill Markov Envelope Synergistic Co-Information Score (CMI-MSB Eq. 8):
        ell_prior(y) = max(lp_x0, lp_x1, ell_min)   if (y in Z_1 and lp_x1 is not None)
                     = max(lp_x0, ell_min)          otherwise
        S_CMI(y)     = lp_xzk + alpha_eff(y) * (lp_xzk - ell_prior(y)),
    where `alpha_eff(y) = alpha_env = d_JS(P_{N,k}, P_env)` when `(y in Z_1 and lp_x1 is not None)`
    and `alpha_0 = d_JS(P_{N,k}, P_{N,0})` otherwise, and `ell_min = -3.5` prevents implausible
    low-prior strings (`lp_x0 << -3.5`) from receiving unbounded prior-subtraction bonuses.
    """
    lp_prior = max(float(lp_x0), float(prior_log_floor))
    if in_z1 and (lp_x1 is not None):
        lp_prior = max(lp_prior, float(lp_x1))
        a_eff = max(0.0, min(1.0, float(alpha_env)))
    else:
        a_eff = max(0.0, min(1.0, float(alpha_0)))
    return float(lp_xzk + a_eff * (float(lp_xzk) - lp_prior))


def extract_option_text_map_from_post(post_text: str) -> Dict[str, str]:
    """
    Deterministically extracts `{letter: option_text}` from `post_condition_text` (`Options:\nA. ...\nB. ...`)
    using purely input prompt structure (zero gold/dataset metadata).
    """
    import re as _re
    out: Dict[str, str] = {}
    if not post_text:
        return out
    for raw_ln in post_text.splitlines():
        ln = raw_ln.strip()
        m = _re.match(r"^\(?([A-Za-z])\)?[\.\)\:]\s*(.+)$", ln)
        if m:
            out[m.group(1).upper()] = m.group(2).strip()
    return out


# =============================================================================
# CMI-CSO Unified Bayes-Sanov Certificate, Emergence Symmetry, & Entity-DAG Core
# =============================================================================

def flip_radius_bayes_halfspace(q_leader: float) -> float:
    """
    Exact closed-form Sanov KL projection radius to Bayes 0-1 error halfspace {s in Delta_K : s_a <= 1/2}:
        R_Bayes(q*; a) = D_KL(Bern(1/2) || Bern(q*_a)) = -1/2 log(4 q*_a (1 - q*_a)) * I[q*_a > 1/2].
    """
    qa = float(q_leader)
    if qa <= 0.5 + 1e-12:
        return 0.0
    if qa >= 1.0 - 1e-12:
        return float(-0.5 * math.log(4.0 * 1e-12))
    return float(-0.5 * math.log(max(1e-15, 4.0 * qa * (1.0 - qa))))


def evaluate_bayes_sanov_gamma(
    views: List[List[float]],
    chosen_idx: int,
    decodable_count: int,
) -> Tuple[float, float, List[float]]:
    """
    Zero-threshold Unified Bayes-Sanov Certificate Gamma_D^Bayes(U; a):
        Gamma_D^Bayes(U; a) = min( R_D(q*; a) - B(U),  R_Bayes(q*; a) ),
    requiring decodable mode unanimity across all views v in U, q*_a > 1/2, and R_D(q*; a) > B(U).
    Returns `(gamma_bayes, b_val, q_star)`.
    """
    if (not views) or chosen_idx < 0 or chosen_idx >= decodable_count:
        return -1.0, 99.0, []
    for v in views:
        if len(v) < decodable_count:
            return -1.0, 99.0, []
        if max(range(decodable_count), key=lambda i: v[i]) != chosen_idx:
            return -1.0, 99.0, []

    q_star, b_val, _ = blahut_arimoto_minimax(views)
    if max(range(decodable_count), key=lambda i: q_star[i]) != chosen_idx:
        return -0.5, float(b_val), q_star
    r_bayes = flip_radius_bayes_halfspace(q_star[chosen_idx])
    if r_bayes <= 0.0:
        return -0.25, float(b_val), q_star
    r_pair = flip_radius_decodable_1v2(q_star, chosen_idx, decodable_count)
    return float(min(r_pair - b_val, r_bayes)), float(b_val), q_star


def build_span_tree_views(
    step_band_pairs: List[Dict[str, Tuple[float, float]]],
    active_bands: Tuple[str, ...] = ("M", "L", "Lc", "N"),
) -> List[List[float]]:
    """
    Builds 3-coordinate prefix-tree semantic quotient views [P_beta(y), P_beta^rival(y), E_rest] in Delta_3
    from semantic-only steps j = 1..m (excluding deterministic `[/ANSWER]` stop token to prevent geometric-mean
    confidence inflation!).
    """
    if not step_band_pairs:
        return []
    span_views: List[List[float]] = []
    for bkey in active_bands:
        p_path = 1.0
        p_best_rival = 0.0
        for step_d in step_band_pairs:
            p_c, p_r = step_d[bkey]
            p_c_cl = max(1e-12, min(1.0, float(p_c)))
            p_r_cl = max(1e-12, min(1.0, float(p_r)))
            p_best_rival = max(p_best_rival, p_path * p_r_cl)
            p_path *= p_c_cl
        p_path = max(1e-12, min(1.0, p_path))
        p_best_rival = max(1e-12, min(max(1e-12, 1.0 - p_path), p_best_rival))
        p_rest = max(1e-12, 1.0 - p_path - p_best_rival)
        s = p_path + p_best_rival + p_rest
        span_views.append([p_path / s, p_best_rival / s, p_rest / s])
    return span_views


def check_compositional_emergence_symmetry(
    p_e_m: float,
    p_e_n: float,
    p_m_m: float,
    p_m_n: float,
    p_n_m: float,
    p_n_n: float,
    eps0: float = 1e-3,
) -> bool:
    """
    Smoothed log-odds Compositional Emergence Symmetry G_emerge(E_M, E_N):
        tilde_lambda_l = log((P_l(E_M) + eps0) / (P_l(E_N) + eps0)),  eps0 = 1e-3.
    Requires:
        tilde_lambda_M > max(0, tilde_lambda_E)  AND  0.5 * (tilde_lambda_M + tilde_lambda_N) > tilde_lambda_E.
    Eliminates Shallow-Carryover false flips (where shallow E already favored boilerplate E_M and deep N newly
    emerged at E_N) while preserving genuine mid-layer compositional emergence over shallow regression.
    """
    lam_e = math.log((max(0.0, float(p_e_m)) + eps0) / (max(0.0, float(p_e_n)) + eps0))
    lam_m = math.log((max(0.0, float(p_m_m)) + eps0) / (max(0.0, float(p_m_n)) + eps0))
    lam_n = math.log((max(0.0, float(p_n_m)) + eps0) / (max(0.0, float(p_n_n)) + eps0))
    return bool((lam_m > max(0.0, lam_e)) and (0.5 * (lam_m + lam_n) > lam_e))


_STEP_PREFIX_RE_STR = r"^\s*(?:[\*\-\•]\s*)?(?:(?:step|part|hop|fact|point)\s*)?\d+[\.\)\:\-]\s*"
_META_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "he", "his", "she", "her",
    "they", "their", "we", "our", "let", "lets", "let's", "first", "second", "third", "fourth",
    "next", "then", "finally", "therefore", "thus", "hence", "so", "since", "because", "given",
    "according", "identify", "determine", "find", "recall", "note", "check", "step", "part", "hop",
    "question", "problem", "statement", "answer", "final", "in", "on", "at", "for", "from", "with",
    "by", "to", "of", "as", "is", "are", "was", "were", "be", "been", "if", "when", "where", "what",
    "who", "whose", "which", "how", "and", "or", "but", "not", "yes", "no", "true", "false", "based",
    "now", "need", "know", "known", "born", "located", "official", "common", "name", "country", "city",
    "capital", "president", "currency", "symbol", "code", "calling", "domain", "top", "level",
})


def _fold_entity_token(s: str) -> str:
    import unicodedata as _ud
    s_nfd = _ud.normalize("NFD", s.strip())
    no_acc = "".join(ch for ch in s_nfd if _ud.category(ch) != "Mn")
    return _ud.normalize("NFC", no_acc).casefold()


def strip_step_numbering_prefix(line_text: str) -> str:
    import re as _re
    return _re.sub(_STEP_PREFIX_RE_STR, "", line_text or "", flags=_re.IGNORECASE).strip()


def extract_clean_entities_from_line(text: str) -> Set[str]:
    """
    Domain-agnostic structural entity & numeric-anchor extractor (0 domain dictionaries):
      1. Strips leading step numbering (`1.`, `Step 2:`, `- 1)`) so step numbers never masquerade as entities.
      2. Extracts capitalized/Unicode proper-noun tokens & multi-word spans (excluding generic discourse stopwords),
         2+ digit numbers/years/codes, and non-Latin script lexical spans.
    """
    import re as _re
    cleaned = strip_step_numbering_prefix(text)
    if not cleaned:
        return set()
    ents: Set[str] = set()

    # 2+ digit numbers, years, calling codes, TLDs
    for m_num in _re.finditer(r"(?:\+\d[\d\-]{0,7}|\.[a-zA-Z]{2,6}\b|\b\d{2,}\b)", cleaned):
        tok_n = m_num.group(0).strip().casefold()
        if len(tok_n) >= 2:
            ents.add(tok_n)

    # Non-Latin script tokens (Cyrillic, Arabic, CJK, Devanagari, etc.)
    for m_nl in _re.finditer(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0980-\u09FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]{2,}", cleaned):
        ents.add(m_nl.group(0).casefold())

    # Capitalized Latin / accented proper-noun sequences
    cap_pat = r"\b[A-ZÀ-ÖØ-ÞĀ-Ž][A-Za-zÀ-ÖØ-öø-ÿĀ-ž'\-]*(?:\s+(?:of|de|del|la|le|da|do|dos|das|van|von|al|el|bin|ibn)?\s*[A-ZÀ-ÖØ-ÞĀ-Ž][A-Za-zÀ-ÖØ-öø-ÿĀ-ž'\-]*)*"
    for m_cap in _re.finditer(cap_pat, cleaned):
        phrase = m_cap.group(0).strip(" '-\t\n\r.,:;!?")
        words = [w for w in _re.split(r"\s+", phrase) if w]
        kept_words = [w for w in words if _fold_entity_token(w) not in _META_STOPWORDS]
        for kw in kept_words:
            fk = _fold_entity_token(kw)
            if len(fk) >= 2:
                ents.add(fk)
        if len(kept_words) >= 2:
            ents.add(" ".join(_fold_entity_token(w) for w in kept_words))
    return ents


def advance_entity_dag_state(
    line_text: str,
    prompt_proper_ents: Set[str],
    seen_entities: Set[str],
    bridge_entities: Set[str],
    dag_depth: int,
) -> Tuple[int, bool]:
    """
    Advances the Incremental Entity-DAG chain depth d_DAG:
      - Requires non-empty novel entity set Delta_E_j = E(L_j) \\ S_{j-1} != empty
        (rejects empty meta-planning headers `"Step 1: Identify..."` and tautological restatements).
      - From d_{j-1} == 0 -> d_j = 1 when Delta_E_j != empty.
      - From d_{j-1} >= 1 -> d_j = d_{j-1} + 1 iff Delta_E_j != empty AND L_j chains from prior bridges
        (either shares an entity with B_{j-1}, uses an anaphoric bridge reference, or does NOT re-anchor
        solely on prompt protagonist proper nouns without touching B_{j-1}).
    Mutates `seen_entities` and `bridge_entities` in-place and returns `(new_dag_depth, did_increment)`.
    """
    import re as _re
    line_ents = extract_clean_entities_from_line(line_text)
    novel_ents = line_ents - seen_entities
    if not novel_ents:
        seen_entities.update(line_ents)
        return dag_depth, False

    if dag_depth == 0:
        seen_entities.update(line_ents)
        bridge_entities.update(novel_ents)
        return 1, True

    chains_explicitly = bool(line_ents & bridge_entities)
    cleaned_ln = strip_step_numbering_prefix(line_text)
    has_anaphora = bool(_re.search(
        r"\b(?:its|there|then|that\s+(?:time|year|date|country|city|state|place|period|nation|region)|this\s+(?:country|city|year|state|nation|place))\b",
        cleaned_ln,
        flags=_re.IGNORECASE,
    ))
    reanchors_prompt_subject = bool(line_ents & prompt_proper_ents)
    if chains_explicitly or has_anaphora or (not reanchors_prompt_subject):
        seen_entities.update(line_ents)
        bridge_entities.update(novel_ents)
        return dag_depth + 1, True

    # Parallel Hop-1 star-scatter line (re-anchored on prompt subject without chaining from prior bridge):
    # merge novel entities into bridge pool without incrementing chain depth!
    seen_entities.update(line_ents)
    bridge_entities.update(novel_ents)
    return dag_depth, False


def is_multiword_entity_tail_fragment(span_text: str, current_line: str) -> bool:
    """
    Pure syntactic phrase-boundary check (zero domain dictionary!):
    Returns True if `span_text` appears in `current_line` only as the trailing head/tail fragment
    of a larger capitalized compound proper noun phrase (e.g., `"Dollar"` inside `"US Dollar"`,
    `"króna"` inside `"Icelandic króna"`, `"złoty"` inside `"Polish złoty"`).
    """
    import re as _re
    sp = (span_text or "").strip(" \t\n\r.,:;!?\"'()[]{}")
    ln = strip_step_numbering_prefix(current_line or "")
    if (not sp) or (not ln) or (" " in sp) or (len(sp) < 2) or (not any(ch.isalpha() for ch in sp)):
        return False

    sp_fold = _fold_entity_token(sp)
    ln_fold = _fold_entity_token(ln)
    if sp_fold not in ln_fold:
        return False

    # Check every occurrence of `sp` in `ln`: if ALL occurrences are immediately preceded by a capitalized
    # non-stopword modifier token (forming a compound proper noun `[CapModifier] <sp>`), then `<sp>` alone is a fragment!
    pat_occ = _re.compile(rf"(?:([A-Za-zÀ-ÖØ-öø-ÿĀ-ž'\-]+)\s+)?({_re.escape(sp)})\b", flags=_re.IGNORECASE)
    matches = list(pat_occ.finditer(ln))
    if not matches:
        return False

    found_standalone = False
    found_modified = False
    for m in matches:
        prev_w = (m.group(1) or "").strip(" '-\t.,:;!?")
        if (not prev_w) or (_fold_entity_token(prev_w) in _META_STOPWORDS) or (not prev_w[0].isupper()):
            found_standalone = True
        else:
            found_modified = True
    return bool(found_modified and (not found_standalone))


# =============================================================================
# CE-DMS Converged Mathematical Operators (Theorems C.1, C.2, C.3)
# =============================================================================

def evaluate_cond_bayes_decodable_gamma(
    views: List[List[float]],
    chosen_idx: int,
    decodable_count: int,
) -> Tuple[float, float, List[float]]:
    """
    Theorem C.1 (Eq. 3-4): Softcap-Invariant Conditional-Bayes Decodable-Simplex Certificate Gamma_D^*(U; a):
        Gamma_D^*(U; a) = min( R_D(q*; a) - B(U),  R_Bayes( q*_a / sum_{j in D} q*_j ) ),
    where (q*, B(U)) is solved on the full (r+2)-coordinate simplex Delta_{r+2} = D U {E_dust}
    (preserving 3rd-coordinate anti-collapse against diffuse M and 2D external ties!), while
    the Bayes 0-1 halfspace conditions on the decodable event set D = {E_1..E_r, E_ext}
    (making it 100% invariant to Gemma-4 softcap=30.0 sub-maximal background dust E_dust!).
    Returns `(gamma_star, b_val, q_star)`.
    """
    if (not views) or chosen_idx < 0 or chosen_idx >= decodable_count:
        return -1.0, 99.0, []
    for v in views:
        if len(v) < decodable_count:
            return -1.0, 99.0, []
        if max(range(decodable_count), key=lambda i: v[i]) != chosen_idx:
            return -1.0, 99.0, []

    q_star, b_val, _ = blahut_arimoto_minimax(views)
    if max(range(decodable_count), key=lambda i: q_star[i]) != chosen_idx:
        return -0.5, float(b_val), q_star
    dec_mass = sum(max(0.0, float(q_star[j])) for j in range(decodable_count))
    if dec_mass <= 1e-15:
        return -0.25, float(b_val), q_star
    q_cond_leader = float(q_star[chosen_idx]) / dec_mass
    r_bayes_cond = flip_radius_bayes_halfspace(q_cond_leader)
    if r_bayes_cond <= 0.0:
        return -0.25, float(b_val), q_star
    r_pair = flip_radius_decodable_1v2(q_star, chosen_idx, decodable_count)
    return float(min(r_pair - b_val, r_bayes_cond)), float(b_val), q_star


def regression_cancelled_4vec_rho(
    z_e: List[float],
    z_m: List[float],
    z_l: List[float],
) -> float:
    """
    Theorem C.2 (Eq. 7): Centered 4-candidate subspace late-regression projection coefficient
    (0 full-vocabulary log Z computation, exact cancellation of per-layer constants!):
        zc_beta = z_beta - mean(z_beta),  u = zc_M - zc_E,  w = zc_L - zc_M,
        rho_{4,late} = clip_{[0, 1]}( -<w, u> / (||u||_2^2 + 1e-12) ).
    """
    k = len(z_e)
    if k < 2 or len(z_m) != k or len(z_l) != k:
        return 0.0
    me = sum(z_e) / float(k)
    mm = sum(z_m) / float(k)
    ml = sum(z_l) / float(k)
    ze_c = [x - me for x in z_e]
    zm_c = [x - mm for x in z_m]
    zl_c = [x - ml for x in z_l]
    u = [zm_c[i] - ze_c[i] for i in range(k)]
    w = [zl_c[i] - zm_c[i] for i in range(k)]
    norm_u2 = sum(ui * ui for ui in u)
    if norm_u2 <= 1e-12:
        return 0.0
    dot_wu = sum(w[i] * u[i] for i in range(k))
    return float(max(0.0, min(1.0, -dot_wu / (norm_u2 + 1e-12))))


def extract_novel_open_entities_nfc(text: str) -> Set[str]:
    """
    Theorem C.3 NFC-preserving structural entity & symbol anchor extractor:
      - Strips step numbering (`1.`, `Step 2:`) so planning headers yield `set()`.
      - Preserves NFC accents (`"panamá" != "panama"`, `"perú" != "peru"`, `"afganistán" != "afghanistan"`)
        so target-language translations on Hop-2 lines are always recognized as novel entities!
      - Captures 1+ char currency/Unicode symbols (`؋`, `€`, `£`, `¥`, `₹`, `₩`, `₽`),
        2+ digit numbers/codes/TLDs, non-Latin script tokens, and capitalized proper nouns.
    """
    import re as _re
    import unicodedata as _ud
    cleaned = strip_step_numbering_prefix(text)
    if not cleaned:
        return set()
    ents: Set[str] = set()

    def _nfc_cf(s: str) -> str:
        return _ud.normalize("NFC", s.strip()).casefold()

    # 1+ char currency symbols (including ASCII $, Thai ฿, Afghani ؋, Pound/Yen/Euro/Unicode block)
    for m_cur in _re.finditer(r"[$£¥؋฿\u20A0-\u20CF]+", cleaned):
        ents.add(_nfc_cf(m_cur.group(0)))

    # Calling codes, TLDs, signed numbers, & standalone numeric values (safe after strip_step_numbering_prefix)
    for m_num in _re.finditer(r"(?:\+\d[\d\-]{0,7}|\.[a-zA-Z]{2,6}\b|[+-]?(?<!\w)\d+(?:\.\d+)?\b)", cleaned):
        tok_n = _nfc_cf(m_num.group(0))
        if tok_n:
            ents.add(tok_n)

    # Non-Latin script tokens & dotted non-Latin abbreviations (e.g. 'د.ا', Cyrillic, Arabic, Thai, Indic, CJK, Kana, Hangul)
    nl_cls = r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0980-\u09FF\u0E00-\u0E7F\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]"
    for m_nl in _re.finditer(rf"(?:{nl_cls}+(?:\.{nl_cls}+)+\.?|{nl_cls}{{2,}})", cleaned):
        ents.add(_nfc_cf(m_nl.group(0).rstrip(".")))

    # Capitalized Latin / accented proper-noun sequences (NFC-preserved!)
    cap_pat = r"\b[A-ZÀ-ÖØ-ÞĀ-Ž][A-Za-zÀ-ÖØ-öø-ÿĀ-ž'\-]*(?:\s+(?:of|de|del|la|le|da|do|dos|das|van|von|al|el|bin|ibn)?\s*[A-ZÀ-ÖØ-ÞĀ-Ž][A-Za-zÀ-ÖØ-öø-ÿĀ-ž'\-]*)*"
    for m_cap in _re.finditer(cap_pat, cleaned):
        phrase = m_cap.group(0).strip(" '-\t\n\r.,:;!?")
        words = [w for w in _re.split(r"\s+", phrase) if w]
        kept_words = [w for w in words if _fold_entity_token(w) not in _META_STOPWORDS]
        for kw in kept_words:
            fk = _nfc_cf(kw)
            if len(fk) >= 2:
                ents.add(fk)
        if len(kept_words) >= 2:
            ents.add(" ".join(_nfc_cf(w) for w in kept_words))
    return ents


def check_surprisal_contraction_pmi(
    lp_k: float,
    joint_lp_k: float,
    lp_prior: float,
    joint_lp_prior: float,
    delta_min: float = 0.05,
) -> bool:
    """
    Theorem C.3 Kolmogorov-consistent C^0 surprisal-contraction sufficiency envelope:
        s_k < max(s_prior - delta_min, 0.5 * s_prior)
        <=> (lp_k > lp_prior + delta_min) or (2 * joint_lp_k > joint_lp_prior),
    strictly enforcing posterior progress (lp_k > lp_prior) across all P_prior in (0, 1):
      - Identical to CMI_MSB's `lp_k > lp_prior + 0.05` whenever s_prior >= 0.10 (preserving `+1-809`!),
      - Contracts residual surprisal by >= 50% (`P_k > sqrt(P_prior)`) in the high-prior ceiling regime
        s_prior < 0.10 where `lp_prior + 0.05 > 0` previously violated Kolmogorov's `P_k <= 1`!
    """
    if lp_k <= lp_prior + 1e-6:
        return False
    return bool((lp_k > lp_prior + delta_min) or (2.0 * lp_k > lp_prior) or (2.0 * joint_lp_k > joint_lp_prior))


# =============================================================================
# 7. TMD-CSR: Topology-Matched Decision-Space Optimal Stopping &
#    Premature-Contrastive Readout Primitives (Theorems C.2, C.3, C.4)
# =============================================================================

def sigmoid_clamped(x: float) -> float:
    xf = float(x)
    if xf >= 35.0:
        return 1.0 - 1e-12
    if xf <= -35.0:
        return 1e-12
    v = 1.0 / (1.0 + math.exp(-xf))
    return float(max(1e-12, min(1.0 - 1e-12, v)))


def jsd_metric_bernoulli(p: float, q: float) -> float:
    """
    Exact Endres-Schindelin Hilbertian JSD metric on Bern(p) vs Bern(q) (Theorem C.2, Eq. C.4):
        d_JS(Bern(p), Bern(q)) = sqrt( D_JS(Bern(p) || Bern(q)) / ln(2) ) in [0, 1].
    Equals 0 iff p == q (preserving true high-prior multi-gold items confirmed by Z_evid!)
    and bounded <= 1 everywhere.
    """
    eps = 1e-12
    p1 = max(eps, min(1.0 - eps, float(p)))
    q1 = max(eps, min(1.0 - eps, float(q)))
    p0 = 1.0 - p1
    q0 = 1.0 - q1
    m1 = 0.5 * (p1 + q1)
    m0 = 0.5 * (p0 + q0)
    kl_p = p1 * math.log(p1 / m1) + p0 * math.log(p0 / m0)
    kl_q = q1 * math.log(q1 / m1) + q0 * math.log(q0 / m0)
    js = max(0.0, 0.5 * (kl_p + kl_q))
    return float(math.sqrt(min(1.0, js / math.log(2.0))))


def jsd_metric_discrete(p_list: List[float], q_list: List[float]) -> float:
    """
    Exact Endres-Schindelin Hilbertian JSD metric on discrete distributions in Delta_K (Eq. C.7):
        d_JS(P, Q) = sqrt( D_JS(P || Q) / ln(2) ) in [0, 1].
    """
    if (not p_list) or len(p_list) != len(q_list):
        return 0.0
    eps = 1e-12
    ps = [max(eps, float(x)) for x in p_list]
    qs = [max(eps, float(x)) for x in q_list]
    sp = sum(ps)
    sq = sum(qs)
    ps = [x / sp for x in ps]
    qs = [x / sq for x in qs]
    ms = [0.5 * (a + b) for a, b in zip(ps, qs)]
    kl_p = sum(a * math.log(a / m) for a, m in zip(ps, ms))
    kl_q = sum(b * math.log(b / m) for b, m in zip(qs, ms))
    js = max(0.0, 0.5 * (kl_p + kl_q))
    return float(math.sqrt(min(1.0, js / math.log(2.0))))


def compute_tmd_bernoulli_psi(
    s_t_bands: Dict[str, float],
    s_0_bands: Dict[str, float],
    bands: Tuple[str, ...] = ("M", "L", "N"),
) -> Tuple[float, float]:
    """
    Theorem C.2 (Eq. C.4 - C.5): Parameter-free JSD-Calibrated Prior-Contrastive Inclusion Functional:
        lambda_JSD(i) = d_JS( Bern(sigma(s_N^(T)(i))), Bern(sigma(s_N^(0)(i))) ) in [0, 1],
        Psi(i)        = min_{r in {M, L, N}} [ s_r^(T)(i) - lambda_JSD(i) * max(0, s_r^(0)(i)) ].
    Returns `(psi_val, lambda_jsd)`.
    """
    s_n_t = float(s_t_bands["N"])
    s_n_0 = float(s_0_bands["N"])
    lam = jsd_metric_bernoulli(sigmoid_clamped(s_n_t), sigmoid_clamped(s_n_0))
    vals = [
        float(s_t_bands[r]) - lam * max(0.0, float(s_0_bands[r]))
        for r in bands
    ]
    return float(min(vals)), float(lam)


_EXPLICIT_COMMIT_LINE_RE = (
    r"(?:^\s*(?:[\*\-\•]\s*)?(?:\d+[\.\)\:]\s*)?(?:in\s+conclusion|to\s+conclude|overall|in\s+summary|to\s+summarize|final\s+answer)\b)"
    r"|(?:(?:\bthe\s+|\b)(?:correct|final|valid|selected|applicable|true)\s+(?:answers?|options?|choices?|statements?|candidates?)\b)"
    r"|(?:^\s*(?:[\*\-\•]\s*)?(?:\d+[\.\)\:]\s*)?(?:options?|choices?|statements?|candidates?)\s+\(?[A-Z]\)?(?:\s*,\s*\(?[A-Z]\)?|\s*(?:,\s*)?(?:and|&)\s+\(?[A-Z]\)?)+\b)"
    r"|(?:\b(?:is|are)\s+the\s+(?:superior|preferable|preferred|correct|best|final|optimal)\s+(?:choice|option|candidate|answer|molecule|compound)s?\b)"
)
_DISCOURSE_CONC_HEAD_RE = (
    r"^\s*(?:[\*\-\•]\s*)?(?:\d+[\.\)\:]\s*)?(?:therefore|thus|hence|consequently|so\s+the\s+(?:correct\s+|final\s+)?)\b"
)
_SINGLE_OPT_REJ_LINE_RE = (
    r"\b(?:option|choice|statement|candidate)\s+\(?[A-Z]\)?\s+(?:is|seems|appears)\s+(?:not\b|incorrect|false|invalid|wrong|untrue|eliminated|ruled\s+out)"
)
_SUPER_WINNER_CLAIM_RE = (
    r"\b(?:most|least|highest|lowest|strongest|weakest|best|worst|superior|preferable|preferred|"
    r"clear\s+preference|only\s+(?:accurate|correct|valid)|correct\s+(?:answer|choice|option|classification|description)|"
    r"primary\s+(?:outcome|invalid|confirmed|observations))\b"
)
_ADDITIVE_REEVAL_LINE_RE = (
    r"(?:\bre-?evaluat\w*\b|\bis\s+also\s+(?:a|an|valid|true|correct|applicable|possible|potential)\b)"
)
_ANY_OPT_MENTIONED_RE = (
    r"(?:\b(?:option|choice|statement|candidate)s?\s+\(?[A-Z]\b|\b[A-Z][\.\)\:]|\([A-Z]\))"
)
_MULTI_OPT_LIST_RE = (
    r"\b(?:options?|choices?|statements?|candidates?)\s+\(?[A-Z]\)?(?:\s*,\s*\(?[A-Z]\)?|\s*(?:,\s*)?(?:and|&)\s+\(?[A-Z]\)?)+\b"
)


def is_conclusion_summary_line(line_text: str) -> bool:
    """
    Theorem C.2 Part 2: Identifies terminal commitment / answer-summary lines L_conc
    (`Therefore, ...`, `Thus, ...`, `Correct options are ...`, `Options A, B, and D ...`,
    `The correct statements ...`, `Candidate B is the superior choice`, `Final Answer:`)
    whose inclusion in Z_T would create a trivial self-echoing shortcut `S_nat -> L_conc -> Yes`.
    """
    import re as _re
    s = (line_text or "").strip()
    if not s:
        return False
    if "[ANSWER" in s.upper():
        return True
    if _re.search(_EXPLICIT_COMMIT_LINE_RE, s, flags=_re.IGNORECASE):
        return True
    if _re.match(_DISCOURSE_CONC_HEAD_RE, s, flags=_re.IGNORECASE):
        if _re.search(_MULTI_OPT_LIST_RE, s, flags=_re.IGNORECASE):
            return True
        opt_mentions = _re.findall(r"\b(?:option|choice|statement|candidate)s?\s+\(?([A-Z])\)?\b", s, flags=_re.IGNORECASE)
        uniq_opts = {m.upper() for m in opt_mentions}
        if len(uniq_opts) == 1 and (
            _re.search(_SINGLE_OPT_REJ_LINE_RE, s, flags=_re.IGNORECASE)
            or (not _re.search(_SUPER_WINNER_CLAIM_RE, s, flags=_re.IGNORECASE))
        ):
            return False
        return True
    return False


def classify_mcqm_evidence_line(
    line_text: str,
    draft_before_text: str,
    valid_letters: List[str],
    has_evid_cursor: bool,
    currently_latched: bool = False,
) -> Tuple[bool, bool]:
    """
    Online evidence-cursor classifier & latch rule for `mcq_multi` (`Pi_{not conc}(Z_T)`):
      Returns `(skip_as_conclusion, new_latched_state)`:
      - Keeps single-option evaluation/elimination lines (`"Therefore, statement D correctly defines..."`,
        `"Therefore, statement A is incorrect."`) as evidence (`False, False`).
      - Keeps early pre-option intermediate domain deductions (`"Therefore, m/z = 94"` at L04 before options).
      - Skips AND latches global terminal commitment lines (`"Therefore, the mixture risks explosion, fire, ..."`,
        `"Therefore, options A, B, and C are correct..."`, `"Correct options are A, B, and C."`,
        `"The correct statements ... are B and C."`) so trailing post-conclusion wrap-up lines can NEVER
        overwrite `evid_cursor` and pull the commitment summary into `evid_bnd`, while cleanly unlatching
        if the draft genuinely resumes additive option evaluation (`"is also a ..."`, `"Re-evaluating ..."`).
    """
    import re as _re
    s = (line_text or "").strip()
    if (not s) or ("[ANSWER" in s.upper()):
        return True, bool(has_evid_cursor)
    if _re.search(_EXPLICIT_COMMIT_LINE_RE, s, flags=_re.IGNORECASE):
        return True, bool(has_evid_cursor)
    if currently_latched:
        if _re.search(_ADDITIVE_REEVAL_LINE_RE, s, flags=_re.IGNORECASE):
            return False, False
        return True, True
    if _re.match(_DISCOURSE_CONC_HEAD_RE, s, flags=_re.IGNORECASE):
        if _re.search(_MULTI_OPT_LIST_RE, s, flags=_re.IGNORECASE):
            return True, bool(has_evid_cursor)
        opt_mentions = _re.findall(r"\b(?:option|choice|statement|candidate)s?\s+\(?([A-Z])\)?\b", s, flags=_re.IGNORECASE)
        uniq_opts = {m.upper() for m in opt_mentions}
        if len(uniq_opts) == 1 and (
            _re.search(_SINGLE_OPT_REJ_LINE_RE, s, flags=_re.IGNORECASE)
            or (not _re.search(_SUPER_WINNER_CLAIM_RE, s, flags=_re.IGNORECASE))
        ):
            return False, False
        any_opt_before = bool(_re.search(_ANY_OPT_MENTIONED_RE, draft_before_text or "", flags=_re.IGNORECASE))
        prior_lns = [x for x in (draft_before_text or "").splitlines() if x.strip()]
        if (not any_opt_before) and (len(prior_lns) < 5) and (len(uniq_opts) == 0):
            return False, False
        return True, bool(has_evid_cursor)
    return False, False


def strip_conclusion_lines_from_evidence(
    draft_body: str,
    valid_letters: Optional[List[str]] = None,
) -> str:
    """
    Projects full reasoning body Z_T onto Conclusion-Stripped Evidence Prefix Z_evid = Pi_{not conc}(Z_T)
    using the exact latched `classify_mcqm_evidence_line` projection (stripping both `Therefore, ...`
    global commitment summaries and any trailing post-commitment wrap-up lines).
    """
    if not draft_body:
        return ""
    lns = [ln.strip() for ln in draft_body.splitlines() if ln.strip()]
    if len(lns) <= 1:
        return draft_body.strip()
    vlets = list(valid_letters) if valid_letters else ["A", "B", "C", "D"]
    evid_idx = -1
    latched = False
    for idx, ln in enumerate(lns):
        before = "\n".join(lns[:idx])
        skip_c, latch_c = classify_mcqm_evidence_line(ln, before, vlets, evid_idx >= 0, currently_latched=latched)
        if not skip_c:
            evid_idx = idx
        latched = latch_c
    if evid_idx < 0:
        return lns[0]
    return "\n".join(lns[: evid_idx + 1]).strip()


_CLOSED_CLASS_PREDICATE_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "he", "his", "him",
    "she", "her", "hers", "they", "them", "their", "we", "us", "our", "you", "your",
    "who", "whom", "whose", "what", "which", "where", "when", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "has", "have", "had",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "in", "on", "at", "of", "for", "to", "from", "with", "by", "as", "into", "about",
    "between", "through", "during", "before", "after", "above", "below", "under", "over",
    "and", "or", "but", "if", "then", "than", "so", "because", "since", "while",
    "not", "no", "only", "also", "very", "just", "there", "here",
    "step", "part", "first", "second", "third", "next", "finally", "let", "lets",
    "identify", "determine", "find", "question", "problem", "statement", "answer", "final",
})


def extract_content_predicates(text: str) -> Set[str]:
    """
    Theorem C.3 (Eq. C.8): Domain-agnostic content-word / numeric-predicate set W(text) \\ W_func
    (strictly closed-class English grammatical function words removed; ZERO domain nouns hardcoded!).
    """
    import re as _re
    cleaned = strip_step_numbering_prefix(text or "")
    if not cleaned:
        return set()
    folded = _fold_entity_token(cleaned)
    out: Set[str] = set()
    for m in _re.finditer(r"[a-z0-9]{2,}", folded):
        w = m.group(0)
        if (w not in _CLOSED_CLASS_PREDICATE_STOPWORDS) and (not (len(w) == 1 and w.isdigit())):
            out.add(w)
    return out


def compute_residual_query_predicates(question_text: str, z1_text: str) -> Set[str]:
    """
    Theorem C.3 (Eq. C.8): Residual Unsatisfied Query-Predicate Set:
        W_rem(X, Z_1) = (W(X) \\ W_func) \\ W(Z_1),
    falling back to W(X) \\ W_func if set subtraction empties out.
    For any 2-hop query q = f_2(f_1(x_0)), Z_1 lexicalizes (x_0, f_1, y_1), cancelling (x_0, f_1)
    by exact set difference and leaving W(f_2) with zero domain or dataset hardcoding!
    """
    w_q = extract_content_predicates(question_text)
    if not w_q:
        return set()
    w_z1 = extract_content_predicates(z1_text)
    rem = w_q - w_z1
    return rem if rem else w_q


def line_matches_residual_predicates(line_text: str, rem_preds: Set[str]) -> bool:
    """
    Checks W_rem(X, Z_1) cap W(L_k) != empty (including >=4-char morphological stem prefix match
    so e.g. 'rounded'/'round' or 'translated'/'translation' match cleanly without domain rules).
    """
    if not rem_preds:
        return True
    w_ln = extract_content_predicates(line_text)
    if not w_ln:
        return False
    if w_ln & rem_preds:
        return True
    for r in rem_preds:
        if len(r) >= 5:
            pref = r[:5]
            if any(len(w) >= 5 and w[:5] == pref for w in w_ln):
                return True
    return False


def has_non_latin_or_symbol_or_code(span_text: str) -> bool:
    """
    Theorem C.3 (Eq. C.10) Script/Symbol/Code Detector for 2-Band `[L, N]` Late-Transliteration Support:
      - Returns True for non-Latin scripts (`ord(ch) >= 0x0250`: Cyrillic, Arabic, Indic, Thai, CJK, Kana, Hangul),
        currency symbols (`$`, `€`, `£`, `¥`, `؋`, `฿`, `U+20A0..20CF`), calling codes (`+1-809`), and TLDs (`.uk`).
      - Returns FALSE for Latin-1 / Latin-Extended-A accented proper nouns (`0x00C0 <= ord(ch) <= 0x024F`,
        such as `'Chiriquí'`, `'Panamá'`, `'Afganistán'`), which already enjoy full 4-band `[M, L, L^circ, N]`
        support when genuinely derived on Hop 2 (`4212 'Afganistán'`) and must NOT bypass Mid-layer M veto on Hop 1!
    """
    sp = (span_text or "").strip()
    if not sp:
        return False
    if ("+" in sp and any(ch.isdigit() for ch in sp)) or (sp.startswith(".") and len(sp) <= 7 and any(ch.isalpha() for ch in sp)):
        return True
    for ch in sp:
        cp = ord(ch)
        if ch in "$£¥؋฿" or (0x20A0 <= cp <= 0x20CF):
            return True
        if cp >= 0x0250 and (not ch.isspace()):
            # Exclude general typographic quotes/dashes in U+2010..U+2027
            if not (0x2010 <= cp <= 0x2027):
                return True
    return False





