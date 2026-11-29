"""
ALTIVE Stage 4: Two-Pass Anchor-Guided Transit-Residual Refresh (`transit_refresh.py`).

Implements:
1. Pass 1: Post-repair high-margin anchor selection (runner-up cost margin >= 0.10, plus
   mutual-NN supplements on sparse corridors) and confidence-weighted median transit-residual
   estimation `tilde_tau = prior_dt + min(1, n_ij / 4) * median(dt - prior_dt)`.
2. Pass 2: Sparse-corridor (`n_ij < 4`) median delay propagation across shared road branches
   and upstream approaches, followed by adaptive maintenance dispatch:
     - Localized drift (`|affected_u| <= 0.15 * N`): in-place `refresh_corridor_transit_fsi`.
     - Intermediate shift (`0.15 * N < |affected_u| <= 0.55 * N`): coupled component matching.
     - Widespread shift (`|affected_u| > 0.55 * N`): full active CSR bipartite matching.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Set, Tuple
import numpy as np

from .bounded_ivm import (
    IVMRepairResult,
    refresh_corridor_transit_fsi,
    run_bounded_ivm,
)
from .fsi_index import (
    AltiveConfig,
    FallbackSlackIndex,
    TrajectoryWorkload,
    _solve_bipartite_matching_from_csr,
    _validated_corridor_ids,
)


@dataclass
class TransitRefreshResult:
    """Result of Two-Pass Anchor-Guided Transit-Residual Refresh."""

    repaired_succ: np.ndarray
    repaired_pred: np.ndarray
    num_probes_extracted: int
    corridors_calibrated_pct: float
    prior_mae_before_sec: Optional[float]
    prior_mae_after_sec: Optional[float]
    refresh_latency_ms: float
    secondary_cascades_repaired: int
    repaired_cost: Optional[np.ndarray] = None


def _compute_active_runner_up_gap(
    fsi: FallbackSlackIndex,
    succ: np.ndarray,
    m_cost: np.ndarray,
    bad_node_mask: np.ndarray,
    certified_bad_edges: Set[Tuple[int, int]],
) -> np.ndarray:
    """
    Vectorized computation of each matched node u's cost margin to its best alternative
    non-quarantined candidate `v' != succ[u]` inside the FSI Top-k_fb table.
    """
    num_nodes = fsi.num_nodes
    k_fb = int(fsi.k_fb)
    dummy_c = float(fsi.dummy_cost)
    if k_fb < 2 or num_nodes == 0:
        return np.full(num_nodes, dummy_c, dtype=np.float32)

    targets = fsi.fb_targets
    costs = fsi.fb_costs.astype(np.float32)
    valid = (targets >= 0) & (targets != succ[:, None])
    safe_t = np.where(targets >= 0, targets, 0)
    valid &= ~bad_node_mask[safe_t]

    sentinel_high = max(1.0, dummy_c + 0.50)
    alt_costs = np.where(valid, costs, sentinel_high)
    if certified_bad_edges:
        for (u_b, v_b) in certified_bad_edges:
            if 0 <= u_b < num_nodes:
                for s_i in range(k_fb):
                    if int(targets[u_b, s_i]) == v_b:
                        alt_costs[u_b, s_i] = sentinel_high

    best_alt = np.min(alt_costs, axis=1)
    return np.maximum(0.0, best_alt - m_cost.astype(np.float32)).astype(np.float32)


def _solve_hybrid_transit_repair(
    workload: TrajectoryWorkload,
    fsi: FallbackSlackIndex,
    stage1_res: IVMRepairResult,
    updated_t_cost: np.ndarray,
    u_all: np.ndarray,
    bad_node_mask: np.ndarray,
    certified_bad_nodes: Set[int],
    certified_bad_edges: Set[Tuple[int, int]],
    alpha: float,
    h_max: int,
    delta_max: float,
    precomputed_vis_cost: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Adaptive maintenance dispatch across localized (`<= 15%`), intermediate (`15%--55%`),
    and widespread (`> 55%`) corridor transit drift regimes.
    """
    num_nodes = workload.num_nodes
    orig_t_cost = workload.cand_time_cost.astype(np.float32)
    dt_cost_diff = updated_t_cost - orig_t_cost
    changed_edge_mask = np.abs(dt_cost_diff) > 1e-3
    if not np.any(changed_edge_mask):
        return stage1_res.repaired_succ, stage1_res.repaired_pred, stage1_res.repaired_cost

    affected_u = np.unique(u_all[changed_edge_mask])
    if len(affected_u) <= int(0.15 * num_nodes):
        aff_cam_arr = np.union1d(
            workload.camera_ids[u_all[changed_edge_mask]],
            workload.camera_ids[workload.cand_indices[changed_edge_mask]],
        )
        affected_cams = {int(c) for c in aff_cam_arr.tolist()}
        fsi_curr = FallbackSlackIndex(
            num_nodes=fsi.num_nodes,
            k_fb=fsi.k_fb,
            dummy_cost=fsi.dummy_cost,
            succ_match=stage1_res.repaired_succ,
            pred_match=stage1_res.repaired_pred,
            match_cost=stage1_res.repaired_cost,
            fb_targets=fsi.fb_targets,
            fb_costs=fsi.fb_costs,
            fb_corridors=fsi.fb_corridors,
            rev_indptr=fsi.rev_indptr,
            rev_sources=fsi.rev_sources,
            rev_costs=fsi.rev_costs,
            rev_corridors=fsi.rev_corridors,
            base_build_time_ms=fsi.base_build_time_ms,
            fsi_extra_time_ms=fsi.fsi_extra_time_ms,
            fsi_build_overhead_pct=fsi.fsi_build_overhead_pct,
            base_memory_bytes=fsi.base_memory_bytes,
            fsi_extra_memory_bytes=fsi.fsi_extra_memory_bytes,
            fsi_memory_overhead_pct=fsi.fsi_memory_overhead_pct,
        )
        rep = refresh_corridor_transit_fsi(
            workload=workload,
            fsi=fsi_curr,
            affected_cameras=affected_cams,
            corrected_time_costs=updated_t_cost,
            alpha=alpha,
            h_max=h_max,
            delta_max=delta_max,
            certified_bad_nodes=certified_bad_nodes,
            certified_bad_edges=certified_bad_edges,
            changed_edge_mask=changed_edge_mask,
            u_all_precomputed=u_all,
        )
        return rep.repaired_succ, rep.repaired_pred, rep.repaired_cost

    v_all = workload.cand_indices
    m_edges = len(v_all)
    meta_vis = (getattr(workload, "metadata", None) or {}).get("cand_vis_cost")
    if precomputed_vis_cost is not None and len(precomputed_vis_cost) == m_edges:
        vis_cost = precomputed_vis_cost
    elif isinstance(meta_vis, np.ndarray) and len(meta_vis) == m_edges:
        vis_cost = meta_vis.astype(np.float32, copy=False)
    else:
        emb = workload.embeddings
        dots = np.empty(m_edges, dtype=np.float32)
        chunk_size = 65536
        for s_idx in range(0, m_edges, chunk_size):
            e_idx = min(s_idx + chunk_size, m_edges)
            dots[s_idx:e_idx] = np.sum(emb[u_all[s_idx:e_idx]] * emb[v_all[s_idx:e_idx]], axis=1)
        vis_cost = np.clip(1.0 - dots, 0.0, 2.0)
    orig_edge_costs = (alpha * vis_cost + (1.0 - alpha) * orig_t_cost).astype(np.float32)
    updated_edge_costs = (alpha * vis_cost + (1.0 - alpha) * updated_t_cost).astype(np.float32)

    active_mask = ~bad_node_mask
    bad_edges_clean = {
        (int(ub), int(vb))
        for (ub, vb) in certified_bad_edges
        if 0 <= int(ub) < num_nodes and 0 <= int(vb) < num_nodes
    }

    if len(affected_u) > int(0.55 * num_nodes):
        return _solve_bipartite_matching_from_csr(
            num_nodes=num_nodes,
            cand_indptr=workload.cand_indptr,
            cand_indices=v_all,
            edge_costs=updated_edge_costs,
            dummy_cost=float(fsi.dummy_cost),
            active_node_mask=active_mask,
            forbidden_edges=bad_edges_clean if bad_edges_clean else None,
        )

    dummy_c = float(fsi.dummy_cost)
    s1_mc = stage1_res.repaired_cost
    tight_bound = np.minimum(dummy_c, s1_mc[u_all] + min(0.12, float(delta_max)))
    comp_cand_e = (
        (changed_edge_mask & ((updated_edge_costs < dummy_c) | (orig_edge_costs < dummy_c)))
        | (np.minimum(updated_edge_costs, orig_edge_costs) < tight_bound)
    ) & active_mask[u_all] & active_mask[v_all]
    e_pos = np.flatnonzero(comp_cand_e)
    eu = u_all[e_pos]
    ev = v_all[e_pos]

    in_comp_u = np.zeros(num_nodes, dtype=bool)
    in_comp_v = np.zeros(num_nodes, dtype=bool)
    in_comp_u[affected_u[active_mask[affected_u]]] = True
    s1_v = stage1_res.repaired_succ
    s1_u = stage1_res.repaired_pred
    for _ in range(3):
        hit_e = in_comp_u[eu]
        in_comp_v[ev[hit_e]] = True
        valid_s1 = (s1_v >= 0) & in_comp_u
        in_comp_v[s1_v[valid_s1]] = True
        valid_p1 = (s1_u >= 0) & in_comp_v
        in_comp_u[s1_u[valid_p1]] = True
        hit_v = in_comp_v[ev]
        in_comp_u[eu[hit_v]] = True
    valid_s1_final = (s1_v >= 0) & in_comp_u
    in_comp_v[s1_v[valid_s1_final]] = True

    comp_edge_costs = np.where(
        in_comp_u[u_all] & in_comp_v[v_all], updated_edge_costs, dummy_c + 1.0
    ).astype(np.float32)
    sub_succ, _, sub_cost = _solve_bipartite_matching_from_csr(
        num_nodes=num_nodes,
        cand_indptr=workload.cand_indptr,
        cand_indices=v_all,
        edge_costs=comp_edge_costs,
        dummy_cost=dummy_c,
        active_node_mask=active_mask,
        forbidden_edges=bad_edges_clean if bad_edges_clean else None,
    )

    out_succ = stage1_res.repaired_succ.copy()
    out_cost = stage1_res.repaired_cost.copy()
    out_succ[in_comp_u] = sub_succ[in_comp_u]
    out_cost[in_comp_u] = sub_cost[in_comp_u]
    out_pred = np.full(num_nodes, -1, dtype=np.int32)
    matched_src = np.flatnonzero(out_succ >= 0)
    out_pred[out_succ[matched_src]] = matched_src.astype(np.int32)
    return out_succ, out_pred, out_cost


def run_two_pass_transit_refresh(
    workload: TrajectoryWorkload,
    fsi: FallbackSlackIndex,
    certified_bad_edges: Set[Tuple[int, int]],
    certified_bad_nodes: Set[int],
    alpha: Optional[float] = None,
    h_max: int = 6,
    nominal_window_sec: float = 22.5,
    delta_max: float = 0.35,
    config: Optional[AltiveConfig] = None,
    *,
    stage3_result: Optional[IVMRepairResult] = None,
    anchor_visual_threshold: float = 0.40,
    anchor_margin_threshold: float = 0.015,
) -> TransitRefreshResult:
    """
    Execute Two-Pass Anchor-Guided Transit-Residual Refresh over post-repair trajectories.
    """
    meta = getattr(workload, "metadata", {}) or {}
    refresh_mode = "two_pass"
    if config is not None:
        alpha = float(config.alpha)
        h_max = int(config.h_max)
        delta_max = float(config.delta_max)
        nominal_window_sec = float(config.nominal_window_sec)
        refresh_mode = str(config.refresh_mode)
    alpha_use = float(meta.get("recommended_alpha", 0.55)) if alpha is None else float(alpha)
    if not (0.0 <= alpha_use <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha_use}")
    if h_max < 1:
        raise ValueError(f"h_max must be >= 1, got {h_max}")
    if nominal_window_sec <= 0.0:
        raise ValueError(f"nominal_window_sec must be > 0.0, got {nominal_window_sec}")
    if delta_max < 0.0:
        raise ValueError(f"delta_max must be >= 0.0, got {delta_max}")
    if anchor_visual_threshold < 0.0 or anchor_margin_threshold < 0.0:
        raise ValueError("anchor thresholds must be nonnegative")

    t0 = time.perf_counter()
    stage1_res = (
        stage3_result
        if stage3_result is not None
        else run_bounded_ivm(
            fsi=fsi,
            certified_bad_edges=certified_bad_edges,
            certified_bad_nodes=certified_bad_nodes,
            h_max=h_max,
            delta_max=delta_max,
        )
    )
    if refresh_mode == "none":
        t1 = time.perf_counter()
        return TransitRefreshResult(
            repaired_succ=stage1_res.repaired_succ,
            repaired_pred=stage1_res.repaired_pred,
            num_probes_extracted=0,
            corridors_calibrated_pct=0.0,
            prior_mae_before_sec=None,
            prior_mae_after_sec=None,
            refresh_latency_ms=float((t1 - t0) * 1000.0),
            secondary_cascades_repaired=0,
            repaired_cost=stage1_res.repaired_cost,
        )

    num_nodes = workload.num_nodes
    bad_node_mask = np.zeros(num_nodes, dtype=bool)
    for b in certified_bad_nodes:
        if 0 <= int(b) < num_nodes:
            bad_node_mask[int(b)] = True

    indptr = workload.cand_indptr
    indices = workload.cand_indices
    m_edges = len(indices)
    cand_br = _validated_corridor_ids(workload.cand_branch_rel)
    if cand_br.shape != (m_edges,):
        raise ValueError("corridor IDs must contain one label per candidate edge")
    sigma_tau = max(0.5, float(meta.get("sigma_tau_sec", nominal_window_sec)))

    prior_dt_edges = getattr(workload, "cand_expected_dt", None)
    true_dt_ref = meta.get("true_corridor_dt", None)
    if (
        prior_dt_edges is not None
        and true_dt_ref is not None
        and len(prior_dt_edges) == m_edges
        and len(true_dt_ref) == m_edges
        and m_edges > 0
    ):
        imp_mask = np.abs(prior_dt_edges - true_dt_ref) > 1e-3
        mae_before = (
            round(float(np.mean(np.abs(prior_dt_edges[imp_mask] - true_dt_ref[imp_mask]))), 2)
            if np.any(imp_mask)
            else 0.0
        )
    else:
        mae_before = None

    if m_edges == 0:
        t1 = time.perf_counter()
        return TransitRefreshResult(
            repaired_succ=stage1_res.repaired_succ,
            repaired_pred=stage1_res.repaired_pred,
            num_probes_extracted=0,
            corridors_calibrated_pct=0.0,
            prior_mae_before_sec=mae_before,
            prior_mae_after_sec=mae_before,
            refresh_latency_ms=float((t1 - t0) * 1000.0),
            secondary_cascades_repaired=0,
            repaired_cost=stage1_res.repaired_cost,
        )

    deg = np.diff(indptr)
    u_all = np.repeat(np.arange(num_nodes, dtype=np.int32), deg)
    v_all = indices

    cam_ids = workload.camera_ids
    ts = workload.timestamps

    cand_dt = (
        workload.cand_dt.astype(np.float32)
        if (workload.cand_dt is not None and len(workload.cand_dt) == m_edges)
        else np.abs(ts[v_all] - ts[u_all]).astype(np.float32)
    )
    prior_tau = (
        prior_dt_edges.astype(np.float32)
        if (prior_dt_edges is not None and len(prior_dt_edges) == m_edges)
        else np.maximum(1.0, cand_dt - workload.cand_time_cost * sigma_tau).astype(np.float32)
    )

    max_cam = max(1, int(np.max(cam_ids)) + 1) if num_nodes > 0 else 1
    if max_cam <= 512:
        cam_u_e = cam_ids[u_all]
        cam_v_e = cam_ids[v_all]
        present_lut = np.zeros((max_cam, max_cam), dtype=bool)
        present_lut[cam_u_e, cam_v_e] = True
        cu_uniq, cv_uniq = np.nonzero(present_lut)
        uniq_codes = cu_uniq.astype(np.int64) * max_cam + cv_uniq.astype(np.int64)
        cid_lut = np.full((max_cam, max_cam), -1, dtype=np.int32)
        cid_lut[cu_uniq, cv_uniq] = np.arange(len(uniq_codes), dtype=np.int32)
        edge_corr_id = cid_lut[cam_u_e, cam_v_e]
        corr_cam_u = cu_uniq.astype(np.int32)
        corr_cam_v = cv_uniq.astype(np.int32)
    else:
        raw_pair_code = cam_ids[u_all].astype(np.int64) * max_cam + cam_ids[v_all].astype(np.int64)
        uniq_codes, edge_corr_id = np.unique(raw_pair_code, return_inverse=True)
        corr_cam_u = (uniq_codes // max_cam).astype(np.int32)
        corr_cam_v = (uniq_codes % max_cam).astype(np.int32)
    num_corridors = len(uniq_codes)

    corr_first_edge = np.zeros(num_corridors, dtype=np.int32)
    corr_first_edge[edge_corr_id] = np.arange(m_edges, dtype=np.int32)
    corr_prior_dt = prior_tau[corr_first_edge].astype(np.float32)
    branch_labels, corr_branch = np.unique(cand_br[corr_first_edge], return_inverse=True)

    gaps = _compute_active_runner_up_gap(
        fsi, stage1_res.repaired_succ, stage1_res.repaired_cost, bad_node_mask, certified_bad_edges
    )
    emb_all = workload.embeddings
    meta_vis_all = meta.get("cand_vis_cost")
    vis_all: Optional[np.ndarray] = (
        meta_vis_all.astype(np.float32, copy=False)
        if (isinstance(meta_vis_all, np.ndarray) and len(meta_vis_all) == m_edges)
        else None
    )

    anc_u_list: list[int] = []
    anc_v_list: list[int] = []
    seen_anc_u = np.zeros(num_nodes, dtype=bool)
    indptr_csr = workload.cand_indptr

    cand_s1 = np.flatnonzero(
        (stage1_res.repaired_succ >= 0)
        & (~bad_node_mask)
        & (gaps >= 0.10)
        & (stage1_res.repaired_cost < float(fsi.dummy_cost) - 0.02)
    )
    if len(cand_s1) > 0:
        v_s1 = stage1_res.repaired_succ[cand_s1]
        valid_s1 = (v_s1 >= 0) & (~bad_node_mask[np.maximum(0, v_s1)])
        u_s1_keep = cand_s1[valid_s1]
        v_s1_keep = v_s1[valid_s1]
        if len(u_s1_keep) > 0:
            dots_s1 = np.sum(emb_all[u_s1_keep] * emb_all[v_s1_keep], axis=1)
            vis_ok_s1 = (1.0 - dots_s1) <= 0.38
            for u_s, v_s in zip(u_s1_keep[vis_ok_s1].tolist(), v_s1_keep[vis_ok_s1].tolist()):
                if (u_s, v_s) not in certified_bad_edges:
                    anc_u_list.append(int(u_s))
                    anc_v_list.append(int(v_s))
                    seen_anc_u[int(u_s)] = True

    n_ij_p1 = np.zeros(num_corridors, dtype=np.int32)
    if len(anc_u_list) > 0:
        au1 = np.asarray(anc_u_list, dtype=np.int32)
        av1 = np.asarray(anc_v_list, dtype=np.int32)
        pc1 = cam_ids[au1].astype(np.int64) * max_cam + cam_ids[av1].astype(np.int64)
        pos1 = np.searchsorted(uniq_codes, pc1)
        ib1 = (pos1 < num_corridors) & (uniq_codes[np.minimum(pos1, num_corridors - 1)] == pc1)
        dts1 = (ts[av1[ib1]] - ts[au1[ib1]]).astype(np.float32)
        plaus1 = (dts1 > 0.2) & (dts1 < 300.0)
        if np.any(plaus1):
            n_ij_p1 = np.bincount(pos1[ib1][plaus1], minlength=num_corridors).astype(np.int32)

    under_p1_corr = n_ij_p1 < 10
    if m_edges > 0 and np.any(under_p1_corr):
        vis_thresh = float(anchor_visual_threshold)
        margin_thresh = float(anchor_margin_threshold)
        degs_csr = np.diff(indptr_csr)
        cand_u_p2 = np.zeros(num_nodes, dtype=bool)
        cand_u_p2[u_all[under_p1_corr[edge_corr_id]]] = True
        cand_u_p2 &= (~bad_node_mask) & (~seen_anc_u) & (degs_csr > 0)
        us_p2_all = np.flatnonzero(cand_u_p2)

        if len(us_p2_all) > 0:
            if vis_all is None:
                vis_all = np.empty(m_edges, dtype=np.float32)
                for s_c in range(0, m_edges, 65536):
                    e_c = min(m_edges, s_c + 65536)
                    vis_all[s_c:e_c] = np.clip(
                        1.0 - np.sum(emb_all[u_all[s_c:e_c]] * emb_all[v_all[s_c:e_c]], axis=1),
                        0.0,
                        2.0,
                    )
            valid_e = (~bad_node_mask[u_all]) & (~bad_node_mask[v_all])
            masked_vis = np.where(valid_e, vis_all, 10.0).astype(np.float32)
            min_in_vis = np.full(num_nodes, 10.0, dtype=np.float32)
            np.minimum.at(min_in_vis, v_all, masked_vis)
            p2_degs = degs_csr[us_p2_all]
            for d_val in np.unique(p2_degs).tolist():
                if d_val <= 0:
                    continue
                us_d = us_p2_all[p2_degs == d_val]
                if len(us_d) == 0:
                    continue
                starts_d = indptr_csr[us_d]
                eb_idx = starts_d[:, None] + np.arange(d_val, dtype=np.int32)[None, :]
                v_2d = v_all[eb_idx]
                c_2d = masked_vis[eb_idx]
                if d_val == 1:
                    best_pos = np.zeros(len(us_d), dtype=np.int32)
                    c1 = c_2d[:, 0]
                    c2 = np.full(len(us_d), 1.0, dtype=np.float32)
                else:
                    part2 = np.argpartition(c_2d, 1, axis=1)[:, :2]
                    rows_d = np.arange(len(us_d))
                    swap_m = c_2d[rows_d, part2[:, 1]] < c_2d[rows_d, part2[:, 0]]
                    p0 = np.where(swap_m, part2[:, 1], part2[:, 0])
                    p1 = np.where(swap_m, part2[:, 0], part2[:, 1])
                    best_pos = p0
                    c1 = c_2d[rows_d, p0]
                    c2 = c_2d[rows_d, p1]
                v_best = v_2d[np.arange(len(us_d)), best_pos]
                e_best = eb_idx[np.arange(len(us_d)), best_pos]
                is_mutual = (
                    under_p1_corr[edge_corr_id[e_best]]
                    & (c1 <= vis_thresh)
                    & ((c2 - c1) >= margin_thresh)
                    & (c1 <= min_in_vis[v_best] + 1e-5)
                )
                for u_m, v_m in zip(us_d[is_mutual].tolist(), v_best[is_mutual].tolist()):
                    if (u_m, v_m) not in certified_bad_edges:
                        anc_u_list.append(int(u_m))
                        anc_v_list.append(int(v_m))

    anc_u = np.asarray(anc_u_list, dtype=np.int32)
    anc_v = np.asarray(anc_v_list, dtype=np.int32)

    n_ij = np.zeros(num_corridors, dtype=np.int32)
    delta_tau = np.zeros(num_corridors, dtype=np.float32)
    tilde_tau = corr_prior_dt.copy()
    total_probes = 0

    if len(anc_u) > 0:
        pair_codes = cam_ids[anc_u].astype(np.int64) * max_cam + cam_ids[anc_v].astype(np.int64)
        pos_in_uniq = np.searchsorted(uniq_codes, pair_codes)
        in_bounds = (pos_in_uniq < num_corridors) & (
            uniq_codes[np.minimum(pos_in_uniq, num_corridors - 1)] == pair_codes
        )
        anc_u = anc_u[in_bounds]
        anc_v = anc_v[in_bounds]
        c_ids = pos_in_uniq[in_bounds].astype(np.int32)
        dts = (ts[anc_v] - ts[anc_u]).astype(np.float32)
        plausible = (dts > 0.2) & (dts < 300.0)
        p1_cids = c_ids[plausible]
        p1_resids = dts[plausible] - corr_prior_dt[p1_cids]
        total_probes = int(np.sum(plausible))

        if total_probes > 0:
            order_p1 = np.argsort(p1_cids, kind="mergesort")
            s_cids = p1_cids[order_p1]
            s_res = p1_resids[order_p1]
            u_cids, split_idx, cnts = np.unique(s_cids, return_index=True, return_counts=True)
            for cid_val, st_i, cnt_i in zip(u_cids.tolist(), split_idx.tolist(), cnts.tolist()):
                n_ij[cid_val] = cnt_i
                med_r = float(np.median(s_res[st_i : st_i + cnt_i]))
                delta_tau[cid_val] = med_r if abs(med_r) > 1.2 else 0.0

            w_ij = np.minimum(1.0, n_ij.astype(np.float32) / 4.0)
            tilde_tau = np.clip(corr_prior_dt + w_ij * delta_tau, 0.5, 300.0).astype(np.float32)

    if num_corridors > 0:
        cal_mask = n_ij >= 4
        if not np.any(cal_mask):
            cal_mask = n_ij >= 2
        if np.any(cal_mask) and np.any(n_ij < 4):
            cal_rel_shift = delta_tau / np.maximum(2.0, corr_prior_dt)
            num_br = len(branch_labels)
            br_med_rel = np.zeros(num_br, dtype=np.float32)
            has_br_cal = np.zeros(num_br, dtype=bool)
            for b_id in range(num_br):
                b_m = cal_mask & (corr_branch == b_id)
                if np.any(b_m):
                    br_med_rel[b_id] = float(np.median(cal_rel_shift[b_m]))
                    has_br_cal[b_id] = True

            sparse_ids = np.flatnonzero(n_ij < 4)
            for cid_s in sparse_ids.tolist():
                b_s = int(corr_branch[cid_s])
                cu_s = int(corr_cam_u[cid_s])
                cv_s = int(corr_cam_v[cid_s])
                same_u_mask = cal_mask & (corr_cam_u == cu_s)
                same_dir_mask = cal_mask & ((corr_cam_u == cu_s) | (corr_cam_v == cv_s))
                cnt_s = int(n_ij[cid_s])
                if cnt_s >= 1:
                    if np.any(same_dir_mask & (corr_branch == b_s)):
                        prop_rel = float(np.median(cal_rel_shift[same_dir_mask & (corr_branch == b_s)]))
                    elif has_br_cal[b_s]:
                        prop_rel = float(br_med_rel[b_s])
                    else:
                        prop_rel = 0.0

                    prop_delta = prop_rel * float(corr_prior_dt[cid_s])
                    if abs(float(delta_tau[cid_s])) <= 1.2 or (float(delta_tau[cid_s]) * prop_delta < 0.0):
                        prop_delta = 0.0
                    w_s = min(1.0, float(cnt_s) / 4.0)
                    eff_prop = (1.0 - w_s) * prop_delta
                else:
                    w_s = 0.0
                    if np.any(same_u_mask & (corr_branch == b_s)):
                        prop_rel = float(np.median(cal_rel_shift[same_u_mask & (corr_branch == b_s)]))
                    elif np.any(same_u_mask):
                        prop_rel = float(np.median(cal_rel_shift[same_u_mask]))
                    else:
                        prop_rel = 0.0
                    eff_prop = 0.45 * prop_rel * float(corr_prior_dt[cid_s])
                tilde_tau[cid_s] = np.float32(
                    np.clip(corr_prior_dt[cid_s] + w_s * delta_tau[cid_s] + eff_prop, 0.5, 300.0)
                )

    est_edge_tau = tilde_tau[edge_corr_id]
    delta_t_cost = (np.abs(cand_dt - est_edge_tau) - np.abs(cand_dt - prior_tau)) / sigma_tau
    updated_t_cost = np.maximum(0.0, workload.cand_time_cost + delta_t_cost).astype(np.float32)

    rep_succ, rep_pred, rep_cost = _solve_hybrid_transit_repair(
        workload=workload,
        fsi=fsi,
        stage1_res=stage1_res,
        updated_t_cost=updated_t_cost,
        u_all=u_all,
        bad_node_mask=bad_node_mask,
        certified_bad_nodes=certified_bad_nodes,
        certified_bad_edges=certified_bad_edges,
        alpha=alpha_use,
        h_max=h_max,
        delta_max=delta_max,
        precomputed_vis_cost=vis_all,
    )

    t1 = time.perf_counter()

    if true_dt_ref is not None and len(true_dt_ref) == m_edges and m_edges > 0:
        imp_mask = np.abs(prior_tau - true_dt_ref) > 1e-3
        if np.any(imp_mask):
            mae_after = round(float(np.mean(np.abs(est_edge_tau[imp_mask] - true_dt_ref[imp_mask]))), 2)
            corridors_calibrated_pct = round(
                float(np.mean(np.abs(est_edge_tau[imp_mask] - true_dt_ref[imp_mask]) < 1.5) * 100.0), 1
            )
        else:
            mae_after = 0.0
            corridors_calibrated_pct = 100.0 if total_probes > 0 else 0.0
    else:
        changed = np.abs(tilde_tau - corr_prior_dt) > 0.25
        corridors_calibrated_pct = round(float(np.mean(changed) * 100.0), 1) if num_corridors > 0 else 0.0
        mae_after = None

    secondary_repaired = int(np.sum(rep_succ != stage1_res.repaired_succ))
    return TransitRefreshResult(
        repaired_succ=rep_succ,
        repaired_pred=rep_pred,
        num_probes_extracted=int(total_probes),
        corridors_calibrated_pct=float(corridors_calibrated_pct),
        prior_mae_before_sec=mae_before,
        prior_mae_after_sec=mae_after,
        refresh_latency_ms=float((t1 - t0) * 1000.0),
        secondary_cascades_repaired=secondary_repaired,
        repaired_cost=rep_cost,
    )
