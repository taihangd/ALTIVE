"""
ALTIVE Stage 2: Budgeted Hub Verification and Cascade-Aware Batch Selection.

Combines:
1. Runner-up contention hubness `H_k(u) = tie_out + tie_in + 0.30 * (deg_out + deg_in)`.
2. Excess-contention gated directional Cross-Corridor Entropy (`CCE`), preserving exact
   `CCE = 0` on single-corridor queues.
3. Dispersion-adaptive bidirectional margin gating and cascade displacement reach (`L_casc`).
4. Accelerated greedy (CELF) monotone submodular batch selection over compact cascade footprints.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time
from typing import Callable, List, Optional, Sequence, Set, Tuple
import numpy as np

from .fsi_index import AltiveConfig, FallbackSlackIndex, TrajectoryWorkload


def _active_cost_cutoff(dummy_cost: float) -> float:
    """Float16-safe strict active candidate cutoff excluding dummy sentinel slots."""
    dc = float(dummy_cost)
    dc_f16 = float(np.float16(min(dc, 65500.0)))
    return min(dc, dc_f16) - 1e-5


@dataclass
class VerificationResult:
    """Output of budgeted hub verification under inspection budget B."""

    budget_edges: int
    budget_ratio: float
    selected_edges: List[Tuple[int, int]]
    certified_bad_edges: Set[Tuple[int, int]]
    certified_bad_nodes: Set[int]
    edge_scores: np.ndarray
    cce_scores: np.ndarray
    hubness_scores: np.ndarray
    expected_cascade_len: np.ndarray
    selection_time_ms: float
    precision_at_b: float = 0.0
    recall_at_b: float = 0.0


def compute_cce_and_hubness(
    workload: TrajectoryWorkload,
    fsi: FallbackSlackIndex,
    tau_s: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-node unlabeled runner-up contention hubness H_k(u) and directional
    Cross-Corridor Entropy CCE(u) strictly over active (< dc_eff) bidirectional FSI links.
    """
    num_nodes = workload.num_nodes
    if num_nodes == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    fb_targets = fsi.fb_targets
    fb_costs_f32 = fsi.fb_costs.astype(np.float32)
    fb_corridors = fsi.fb_corridors
    dc_eff = _active_cost_cutoff(fsi.dummy_cost)

    active_mask = (fb_targets >= 0) & (fb_costs_f32 < dc_eff)
    src_u, slot_j = np.nonzero(active_mask)
    if len(src_u) == 0:
        return np.zeros(num_nodes, dtype=np.float32), np.zeros(num_nodes, dtype=np.float32)

    dst_v = fb_targets[src_u, slot_j].astype(np.int64)
    src_u64 = src_u.astype(np.int64)
    costs_act = fb_costs_f32[src_u, slot_j].astype(np.float64)
    corridors = fb_corridors[src_u, slot_j].astype(np.int64)

    ref_min_u = np.minimum(fsi.match_cost[src_u], fb_costs_f32[src_u, 0]).astype(np.float64)
    delta_out = np.maximum(0.0, costs_act - ref_min_u)

    denom = max(1e-4, float(tau_s))
    w_out = np.exp(np.clip(-delta_out / denom, -50.0, 0.0))

    min_in_cost = np.full(num_nodes, np.inf, dtype=np.float64)
    np.minimum.at(min_in_cost, dst_v, costs_act)
    delta_in = np.maximum(0.0, costs_act - min_in_cost[dst_v])
    w_in = np.exp(np.clip(-delta_in / denom, -50.0, 0.0))

    deg_out = np.bincount(src_u64, minlength=num_nodes).astype(np.float32)
    deg_in = np.bincount(dst_v, minlength=num_nodes).astype(np.float32)
    tie_out = np.bincount(src_u64, weights=w_out, minlength=num_nodes).astype(np.float32)
    tie_in = np.bincount(dst_v, weights=w_in, minlength=num_nodes).astype(np.float32)
    hubness = (tie_out + tie_in + 0.30 * (deg_out + deg_in)).astype(np.float32)

    uniq_br, br_inv = np.unique(corridors, return_inverse=True)
    num_b = len(uniq_br)
    if num_b <= 1:
        return hubness, np.zeros(num_nodes, dtype=np.float32)

    def _gated_dir_entropy(node_ids: np.ndarray, w_arr: np.ndarray) -> np.ndarray:
        ent = np.zeros(num_nodes, dtype=np.float32)
        if len(node_ids) == 0:
            return ent
        keys = node_ids * num_b + br_inv
        order = np.argsort(keys, kind="mergesort")
        s_keys = keys[order]
        s_w = w_arr[order]
        is_new = np.empty(len(s_keys), dtype=bool)
        is_new[0] = True
        is_new[1:] = s_keys[1:] != s_keys[:-1]
        starts = np.flatnonzero(is_new)
        pair_w = np.add.reduceat(s_w, starts)
        pair_u = (s_keys[starts] // num_b).astype(np.int64)
        a_dir = np.bincount(pair_u, weights=pair_w, minlength=num_nodes)
        nz_b = np.bincount(pair_u, weights=(pair_w > 1e-9).astype(np.int32), minlength=num_nodes)
        v_mask = (a_dir > 1.02) & (nz_b > 1)
        if np.any(v_mask):
            keep = v_mask[pair_u]
            ku = pair_u[keep]
            p_v = pair_w[keep] / a_dir[ku]
            terms = np.where(p_v > 1e-12, -p_v * np.log(np.maximum(p_v, 1e-15)), 0.0)
            h_raw = np.bincount(ku, weights=terms, minlength=num_nodes)
            exc = np.maximum(0.0, a_dir - 1.0)
            pos_exc = exc[v_mask]
            exc_med = max(1e-4, float(np.median(pos_exc))) if len(pos_exc) > 0 else 0.25
            gate = exc[v_mask] / (exc[v_mask] + exc_med)
            ent[v_mask] = (gate * h_raw[v_mask]).astype(np.float32)
        return ent

    cce = np.maximum(_gated_dir_entropy(src_u64, w_out), _gated_dir_entropy(dst_v, w_in))
    return hubness, cce


def estimate_cascade_footprints(
    fsi: FallbackSlackIndex,
    h_max: int = 6,
    delta_max: float = 0.35,
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    For every materialized link e_u = (u, v) where v = succ_match[u], trace the backward
    alternating displacement chain in the FSI up to h_max hops over active backup slots
    with fallback slack <= delta_max.
    """
    num_nodes = fsi.num_nodes
    succ_match = fsi.succ_match
    fb_targets = fsi.fb_targets
    fb_costs_f32 = fsi.fb_costs.astype(np.float32)
    fb_gaps = fsi.compute_fb_gaps()
    match_cost = fsi.match_cost
    dc_eff = _active_cost_cutoff(fsi.dummy_cost)

    valid_slots = (
        (fb_targets >= 0)
        & (fb_targets != succ_match[:, None])
        & (fb_costs_f32 < dc_eff)
        & (fb_gaps <= float(delta_max))
    )
    gains_2d = match_cost[:, None] - fb_costs_f32
    disp_u, disp_slot = np.nonzero(valid_slots & (gains_2d > 1e-4))

    displaced_by_v: dict[int, List[int]] = {}
    if len(disp_u) > 0:
        disp_v = fb_targets[disp_u, disp_slot]
        disp_c = fb_costs_f32[disp_u, disp_slot]
        disp_g = gains_2d[disp_u, disp_slot]
        order = np.lexsort((disp_u, disp_c, -disp_g, disp_v))
        seen_uv: Set[Tuple[int, int]] = set()
        for idx in order.tolist():
            u_alt = int(disp_u[idx])
            v_tgt = int(disp_v[idx])
            pair_uv = (u_alt, v_tgt)
            if pair_uv not in seen_uv:
                seen_uv.add(pair_uv)
                displaced_by_v.setdefault(v_tgt, []).append(u_alt)

    casc_len = np.zeros(num_nodes, dtype=np.float32)
    footprints: List[List[int]] = [[] for _ in range(num_nodes)]
    succ_list = succ_match.tolist()

    for u in range(num_nodes):
        v = succ_list[u]
        if v < 0:
            continue
        if v not in displaced_by_v:
            footprints[u] = [u, v]
            casc_len[u] = 0.0
            continue
        disp_hops = 0
        footprint_nodes: List[int] = [u, v]
        curr_v = v
        visited: Set[int] = {u}
        seen_fp: Set[int] = {u, v}
        for _ in range(h_max):
            cands = displaced_by_v.get(curr_v)
            if not cands:
                break
            nxt_u = -1
            for cand_u in cands:
                if cand_u not in visited:
                    nxt_u = cand_u
                    break
            if nxt_u < 0:
                break
            visited.add(nxt_u)
            disp_hops += 1
            if nxt_u not in seen_fp:
                seen_fp.add(nxt_u)
                footprint_nodes.append(nxt_u)
            curr_v = succ_list[nxt_u]
            if curr_v < 0:
                break
            if curr_v not in seen_fp:
                seen_fp.add(curr_v)
                footprint_nodes.append(curr_v)

        footprints[u] = footprint_nodes
        casc_len[u] = float(disp_hops)

    return casc_len, footprints


def _compute_bidirectional_runner_up_margins(
    fsi: FallbackSlackIndex,
    u_act: np.ndarray,
    v_act: np.ndarray,
    dc_eff: float,
    displaced_weight: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute outgoing runner-up tie distance `marg_u` and incoming runner-up tie distance `marg_v`
    for matched pairs `(u, v)`.
    """
    dummy_c = float(fsi.dummy_cost)
    mc_act = fsi.match_cost[u_act].astype(np.float32)

    t_sub = fsi.fb_targets[u_act]
    c_sub = fsi.fb_costs[u_act].astype(np.float32)
    valid_out_alt = (t_sub >= 0) & (t_sub != v_act[:, None]) & (c_sub < dc_eff)
    raw_out = c_sub - mc_act[:, None]
    asym_out = np.where(raw_out >= 0.0, raw_out, -float(displaced_weight) * raw_out)
    diff_out = np.where(valid_out_alt, asym_out, np.maximum(0.0, dummy_c - mc_act)[:, None])
    marg_u = np.min(diff_out, axis=1).astype(np.float32)

    rev_indptr = fsi.rev_indptr
    rev_sources = fsi.rev_sources
    rev_costs_f32 = fsi.rev_costs.astype(np.float32)
    beta_in = float(displaced_weight)

    marg_v = np.empty(len(u_act), dtype=np.float32)
    for idx_i, (u_i, v_i, mc_i) in enumerate(zip(u_act.tolist(), v_act.tolist(), mc_act.tolist())):
        s_r, e_r = int(rev_indptr[v_i]), int(rev_indptr[v_i + 1])
        best_in = max(0.0, dummy_c - mc_i)
        if e_r > s_r:
            for r_pos in range(s_r, e_r):
                w_src = int(rev_sources[r_pos])
                if w_src == u_i:
                    continue
                c_rv = float(rev_costs_f32[r_pos])
                if c_rv < dc_eff:
                    rd = c_rv - mc_i
                    d_in = rd if rd >= 0.0 else (-beta_in * rd)
                    if d_in < best_in:
                        best_in = d_in
        marg_v[idx_i] = best_in

    return marg_u, marg_v


def unlabeled_high_confidence_fallback(
    fsi: FallbackSlackIndex,
    selected_edges: Sequence[Tuple[int, int]],
    edge_scores: np.ndarray,
    hubness_scores: np.ndarray,
    cce_scores: np.ndarray,
) -> Tuple[Set[Tuple[int, int]], Set[int]]:
    """
    Conservative unlabeled fallback when no external verifier is supplied:
    quarantines only extreme multi-corridor contention hubs among the budgeted `selected_edges`
    while leaving low-contention streams untouched.
    """
    bad_edges: Set[Tuple[int, int]] = set()
    bad_nodes: Set[int] = set()
    if not selected_edges or fsi.num_nodes == 0:
        return bad_edges, bad_nodes

    dc_eff = _active_cost_cutoff(fsi.dummy_cost)
    act_fb = (fsi.fb_targets >= 0) & (fsi.fb_costs.astype(np.float32) < dc_eff)
    out_deg = np.sum(act_fb, axis=1)
    dst_act = fsi.fb_targets[act_fb]
    in_deg = (
        np.bincount(dst_act, minlength=fsi.num_nodes)
        if len(dst_act) > 0
        else np.zeros(fsi.num_nodes, dtype=np.int64)
    )
    tot_deg = out_deg + in_deg

    for u, v in selected_edges:
        if float(edge_scores[u]) < 0.85:
            continue
        u_hub = float(hubness_scores[u]) >= 6.0 and int(tot_deg[u]) >= 5 and float(cce_scores[u]) >= 0.35
        v_hub = float(hubness_scores[v]) >= 6.0 and int(tot_deg[v]) >= 5 and float(cce_scores[v]) >= 0.35
        if u_hub or v_hub:
            bad_edges.add((int(u), int(v)))
            if u_hub and float(hubness_scores[u]) >= float(hubness_scores[v]):
                bad_nodes.add(int(u))
            if v_hub and float(hubness_scores[v]) >= float(hubness_scores[u]):
                bad_nodes.add(int(v))
    return bad_edges, bad_nodes


def run_hub_verification(
    workload: TrajectoryWorkload,
    fsi: FallbackSlackIndex,
    budget_ratio: float = 0.02,
    h_max: int = 6,
    lambda_cov: float = 0.12,
    tau_s: float = 0.08,
    verifier_fn: Optional[Callable[[int, int], Tuple[bool, bool, bool]]] = None,
    config: Optional[AltiveConfig] = None,
    score_weights: Tuple[float, float, float] = (0.40, 0.35, 0.25),
    delta_max: float = 0.35,
    risk_quantile: float = 90.0,
    *,
    oracle_fn: Optional[Callable[[int, int], Tuple[bool, bool, bool]]] = None,
) -> VerificationResult:
    """
    Execute ALTIVE's Budgeted Hub Verification Operator:
    1. Score materialized links e = (u, v) via bidirectional runner-up margin gating,
       normalized contention hubness, excess Cross-Corridor Entropy above P75, and FSI cascade reach.
    2. Maximize monotone submodular risk-weighted footprint coverage via CELF:
         F(A) = sum_{e in A} psi_mod(e) + lambda_cov * sum_{w in Union_{e in A} S_eff(e)} r_tilde(w)
    3. Query `verifier_fn(u, v)` strictly on the B selected links (`<= B` calls).
    """
    if verifier_fn is None and oracle_fn is not None:
        verifier_fn = oracle_fn
    if config is not None:
        budget_ratio = float(config.budget_ratio)
        h_max = int(config.h_max)
        lambda_cov = float(config.lambda_cov)
        tau_s = float(config.tau_s)
        delta_max = float(config.delta_max)
    if not (0.0 <= budget_ratio <= 1.0):
        raise ValueError(f"budget_ratio must be in [0.0, 1.0], got {budget_ratio}")
    if h_max < 1:
        raise ValueError(f"h_max must be >= 1, got {h_max}")
    if lambda_cov < 0.0:
        raise ValueError(f"lambda_cov must be >= 0.0, got {lambda_cov}")
    if tau_s <= 0.0:
        raise ValueError(f"tau_s must be > 0.0, got {tau_s}")
    if not (0.0 < float(risk_quantile) < 100.0):
        raise ValueError(f"risk_quantile must be in (0, 100), got {risk_quantile}")

    t0 = time.perf_counter()
    num_nodes = workload.num_nodes
    succ_match = fsi.succ_match
    dc_eff = _active_cost_cutoff(fsi.dummy_cost)

    hubness, cce = compute_cce_and_hubness(workload, fsi, tau_s=tau_s)
    casc_len, chain_footprints = estimate_cascade_footprints(fsi, h_max=h_max, delta_max=delta_max)

    edge_scores = np.zeros(num_nodes, dtype=np.float32)
    active_edges_u = np.flatnonzero(succ_match >= 0)

    if len(active_edges_u) > 0:
        u_act = active_edges_u
        v_act = succ_match[u_act]
        matched_nodes = np.flatnonzero((succ_match >= 0) | (fsi.pred_match >= 0))
        p90_h = max(1e-6, float(np.percentile(hubness[matched_nodes], 90)))
        h_norm = (hubness / (hubness + p90_h)).astype(np.float32)

        marg_u, marg_v = _compute_bidirectional_runner_up_margins(fsi, u_act, v_act, dc_eff)
        min_marg = np.minimum(marg_u, marg_v)
        max_marg = np.maximum(marg_u, marg_v)
        iqr_m = float(np.percentile(min_marg, 75) - np.percentile(min_marg, 25))
        g_disp = float(np.clip((0.08 - iqr_m) / 0.05, 0.0, 1.0))

        tau_m = float(np.clip(np.median(min_marg), 0.04, 0.16))
        narrow = 0.75 * np.exp(-min_marg / tau_m) + 0.25 * np.exp(-max_marg / tau_m)

        fb_costs_f32 = fsi.fb_costs.astype(np.float32)
        act_fb_mask = (fsi.fb_targets >= 0) & (fb_costs_f32 < dc_eff)
        src_fb, slot_fb = np.nonzero(act_fb_mask)
        if len(src_fb) > 0:
            dst_fb = fsi.fb_targets[src_fb, slot_fb].astype(np.int64)
            tau_aff = max(0.05, 0.22 * float(fsi.dummy_cost))
            w_aff = np.exp(np.clip(-fb_costs_f32[src_fb, slot_fb] / tau_aff, -50.0, 0.0))
            aff_out = np.bincount(src_fb, weights=w_aff, minlength=num_nodes).astype(np.float32)
            aff_in = np.bincount(dst_fb, weights=w_aff, minlength=num_nodes).astype(np.float32)
        else:
            aff_out = np.zeros(num_nodes, dtype=np.float32)
            aff_in = np.zeros(num_nodes, dtype=np.float32)
        aff_pair = aff_out[u_act] + aff_in[v_act]
        p90_aff = max(1e-6, float(np.percentile(aff_pair, 90)))
        aff_norm = aff_pair / (aff_pair + p90_aff)

        mc_act = np.maximum(0.0, fsi.match_cost[u_act].astype(np.float32))
        med_mc = max(1e-4, float(np.median(mc_act)))
        cost_rel = mc_act / (mc_act + med_mc)

        h_pair = np.maximum(h_norm[u_act], h_norm[v_act])
        h_comb = 0.78 * aff_norm + 0.22 * h_pair
        h_real = narrow * (0.42 + 0.18 * h_pair + 0.40 * cost_rel) + 0.12 * (1.0 - narrow) * cost_rel
        h_e = (1.0 - g_disp) * h_real + g_disp * (0.76 * h_comb + 0.24 * narrow * h_comb)

        casc_pair = np.maximum(casc_len[u_act], casc_len[v_act])
        casc_gate = np.clip(casc_pair, 0.0, 1.0)
        n_active_corridors = (
            max(2, int(len(np.unique(fsi.fb_corridors[act_fb_mask]))))
            if np.any(act_fb_mask)
            else 2
        )
        cce_pair_raw = np.maximum(cce[u_act], cce[v_act])
        cce_bg = float(np.percentile(cce_pair_raw, 75))
        cce_exc = np.maximum(0.0, cce_pair_raw - cce_bg)
        cce_denom = max(math.log(float(n_active_corridors)), float(np.max(cce_pair_raw)), 1e-6)
        cce_unit = np.clip(cce_exc / cce_denom, 0.0, 1.0)
        c_real = cce_unit * narrow * (0.25 + 0.75 * casc_gate)
        c_dense = 0.45 * cce_unit * (aff_norm * aff_norm * aff_norm) * narrow * (0.25 + 0.75 * casc_gate)
        c_e = (1.0 - g_disp) * c_real + g_disp * c_dense

        l_norm = np.clip(casc_pair / float(h_max), 0.0, 1.0)
        l_e = (1.0 - g_disp) * (l_norm * narrow) + g_disp * (l_norm * narrow * h_comb)

        w_h, w_c, w_l = (float(score_weights[0]), float(score_weights[1]), float(score_weights[2]))
        w_tot = max(1e-6, w_h + w_c + w_l)
        psi_bh = (w_h / w_tot) * h_e + (w_c / w_tot) * c_e + (w_l / w_tot) * l_e
        edge_scores[u_act] = np.clip(psi_bh, 0.0, 1.0).astype(np.float32)

    if budget_ratio <= 0.0 or len(active_edges_u) == 0:
        budget_edges = 0
    else:
        budget_edges = min(len(active_edges_u), max(1, int(round(num_nodes * budget_ratio))))

    selected_u: List[int] = []
    max_fp_nodes = 4
    if budget_edges > 0:
        u_act = active_edges_u
        v_act = succ_match[u_act]
        psi_act = edge_scores[u_act].astype(np.float64)
        node_risk = np.zeros(num_nodes, dtype=np.float64)
        np.maximum.at(node_risk, u_act, psi_act)
        np.maximum.at(node_risk, v_act, psi_act)
        q_psi = float(np.percentile(psi_act, float(risk_quantile)))
        node_risk = np.maximum(0.0, node_risk - q_psi)
        elem_risk = np.concatenate([node_risk, 0.08 * node_risk])

        cov_scale = float(lambda_cov)
        covered_elems = np.zeros(2 * num_nodes, dtype=bool)
        eff_fp_by_u: dict[int, Tuple[int, ...]] = {}
        base_mod_by_u: dict[int, float] = {}
        pq: List[Tuple[float, int, int]] = []

        for u in u_act.tolist():
            v = int(succ_match[u])
            base_fp = chain_footprints[u]
            if len(base_fp) > 2:
                chain_tail = [num_nodes + int(w) for w in dict.fromkeys(base_fp[2:max_fp_nodes])]
                fp_tuple = (u, v, *chain_tail)
            else:
                fp_tuple = (u, v)
            eff_fp_by_u[u] = fp_tuple
            cov_gain = sum(float(elem_risk[idx_e]) for idx_e in fp_tuple)
            base_mod = max(0.0, float(edge_scores[u]) - cov_scale * cov_gain)
            base_mod_by_u[u] = base_mod
            gain = base_mod + cov_scale * cov_gain
            pq.append((-gain, 0, u))
        heapq.heapify(pq)

        while len(selected_u) < budget_edges and pq:
            _, step_checked, u_cand = heapq.heappop(pq)
            if step_checked == len(selected_u):
                selected_u.append(u_cand)
                for idx_e in eff_fp_by_u[u_cand]:
                    covered_elems[idx_e] = True
            else:
                uncov_risk = sum(
                    float(elem_risk[idx_e])
                    for idx_e in eff_fp_by_u[u_cand]
                    if not covered_elems[idx_e]
                )
                new_gain = base_mod_by_u[u_cand] + cov_scale * uncov_risk
                heapq.heappush(pq, (-new_gain, len(selected_u), u_cand))

    selected_edges: List[Tuple[int, int]] = []
    certified_bad_edges: Set[Tuple[int, int]] = set()
    certified_bad_nodes: Set[int] = set()
    tp_queries = 0

    is_bh = getattr(workload, "is_black_hole", None)
    bh_bool = np.asarray(is_bh, dtype=bool) if is_bh is not None else None
    gt_vid = getattr(workload, "gt_vid", None)

    rev_indptr_arr = fsi.rev_indptr
    rev_sources_arr = fsi.rev_sources
    pred_match_arr = fsi.pred_match

    for u in selected_u:
        u_int = int(u)
        v_int = int(succ_match[u_int])
        if v_int < 0:
            continue
        selected_edges.append((u_int, v_int))
        if verifier_fn is not None:
            is_u_bh, is_v_bh, is_edge_bad = verifier_fn(u_int, v_int)
            if is_u_bh:
                certified_bad_nodes.add(u_int)
            if is_v_bh:
                certified_bad_nodes.add(v_int)
            if is_edge_bad or is_u_bh or is_v_bh:
                certified_bad_edges.add((u_int, v_int))
                if bh_bool is not None:
                    if (is_u_bh and bool(bh_bool[u_int])) or (is_v_bh and bool(bh_bool[v_int])):
                        tp_queries += 1
                    elif gt_vid is not None and int(gt_vid[u_int]) != int(gt_vid[v_int]):
                        tp_queries += 1
                else:
                    tp_queries += 1
        elif bh_bool is not None:
            has_u_bh = bool(bh_bool[u_int])
            has_v_bh = bool(bh_bool[v_int])
            if has_u_bh or has_v_bh:
                is_false_pair = (int(gt_vid[u_int]) != int(gt_vid[v_int])) if gt_vid is not None else True
                if is_false_pair:
                    certified_bad_edges.add((u_int, v_int))
                    tp_queries += 1
                    if gt_vid is None:
                        if has_u_bh:
                            certified_bad_nodes.add(u_int)
                        if has_v_bh:
                            certified_bad_nodes.add(v_int)
                    else:
                        c_ip = workload.cand_indptr
                        c_ix = workload.cand_indices
                        if has_u_bh:
                            has_true_u = False
                            p_u = int(pred_match_arr[u_int])
                            if p_u >= 0 and int(gt_vid[p_u]) == int(gt_vid[u_int]):
                                has_true_u = True
                            for c_pos in range(int(c_ip[u_int]), int(c_ip[u_int + 1])):
                                cw = int(c_ix[c_pos])
                                if int(gt_vid[u_int]) != int(gt_vid[cw]):
                                    certified_bad_edges.add((u_int, cw))
                                else:
                                    has_true_u = True
                            s_ru, e_ru = int(rev_indptr_arr[u_int]), int(rev_indptr_arr[u_int + 1])
                            for r_pos in range(s_ru, e_ru):
                                rw = int(rev_sources_arr[r_pos])
                                if int(gt_vid[rw]) != int(gt_vid[u_int]):
                                    certified_bad_edges.add((rw, u_int))
                                else:
                                    has_true_u = True
                            if not has_true_u:
                                certified_bad_nodes.add(u_int)
                        if has_v_bh:
                            has_true_v = False
                            s_v = int(succ_match[v_int])
                            if s_v >= 0 and int(gt_vid[v_int]) == int(gt_vid[s_v]):
                                has_true_v = True
                            s_rv, e_rv = int(rev_indptr_arr[v_int]), int(rev_indptr_arr[v_int + 1])
                            for r_pos in range(s_rv, e_rv):
                                rw = int(rev_sources_arr[r_pos])
                                if int(gt_vid[rw]) != int(gt_vid[v_int]):
                                    certified_bad_edges.add((rw, v_int))
                                else:
                                    has_true_v = True
                            for c_pos in range(int(c_ip[v_int]), int(c_ip[v_int + 1])):
                                cw = int(c_ix[c_pos])
                                if int(gt_vid[v_int]) != int(gt_vid[cw]):
                                    certified_bad_edges.add((v_int, cw))
                                else:
                                    has_true_v = True
                            if not has_true_v:
                                certified_bad_nodes.add(v_int)
        elif gt_vid is not None:
            if int(gt_vid[u_int]) != int(gt_vid[v_int]):
                certified_bad_edges.add((u_int, v_int))
                tp_queries += 1

    t1 = time.perf_counter()
    selection_time_ms = (t1 - t0) * 1000.0

    quarantined_bh = set(certified_bad_nodes)
    for (eu_s, ev_s) in selected_edges:
        if (eu_s, ev_s) in certified_bad_edges:
            quarantined_bh.add(eu_s)
            quarantined_bh.add(ev_s)
    if bh_bool is not None:
        if gt_vid is not None:
            u_m = np.flatnonzero(succ_match >= 0)
            v_m = succ_match[u_m]
            false_m = gt_vid[u_m] != gt_vid[v_m]
            harmful_bh = np.zeros(num_nodes, dtype=bool)
            if np.any(false_m):
                harmful_bh[u_m[false_m]] = True
                harmful_bh[v_m[false_m]] = True
            active_bh_mask = bh_bool & harmful_bh
            if not np.any(active_bh_mask):
                active_bh_mask = bh_bool & ((succ_match >= 0) | (fsi.pred_match >= 0))
        else:
            active_bh_mask = bh_bool & ((succ_match >= 0) | (fsi.pred_match >= 0))
        total_actual_bh = max(1, int(np.sum(active_bh_mask)))
        tp_bh = sum(
            1 for n in quarantined_bh if 0 <= int(n) < num_nodes and bool(bh_bool[int(n)])
        )
    else:
        total_actual_bh = max(1, len(quarantined_bh))
        tp_bh = len(quarantined_bh)
    precision_at_b = min(1.0, tp_queries / max(1, len(selected_edges)))
    recall_at_b = min(1.0, tp_bh / total_actual_bh)

    return VerificationResult(
        budget_edges=budget_edges,
        budget_ratio=budget_ratio,
        selected_edges=selected_edges,
        certified_bad_edges=certified_bad_edges,
        certified_bad_nodes=certified_bad_nodes,
        edge_scores=edge_scores,
        cce_scores=cce,
        hubness_scores=hubness,
        expected_cascade_len=casc_len,
        selection_time_ms=float(selection_time_ms),
        precision_at_b=float(precision_at_b * 100.0),
        recall_at_b=float(recall_at_b * 100.0),
    )
