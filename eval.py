"""Disjoint trajectory extraction, optional IDF1/CRR accuracy, and latency/memory telemetry."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from altive.pipeline import PipelineExecutionResult


def extract_trajectories_from_matching(
    num_nodes: int,
    succ_match: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Extract disjoint trajectory chains from one-to-one successor array `succ_match` of shape (N,)
    and assign each active sighting a predicted trajectory ID.
    """
    pred_match = np.full(num_nodes, -1, dtype=np.int32)
    for u in range(num_nodes):
        if active_mask is not None and not active_mask[u]:
            continue
        v = int(succ_match[u])
        if v >= 0 and (active_mask is None or active_mask[v]):
            pred_match[v] = u

    visited = np.zeros(num_nodes, dtype=bool)
    pred_traj_id = np.full(num_nodes, -1, dtype=np.int32)
    trajectories: List[List[int]] = []

    for u in range(num_nodes):
        if active_mask is not None and not active_mask[u]:
            visited[u] = True
            continue
        if pred_match[u] == -1 and not visited[u]:
            chain: List[int] = []
            curr = u
            tid = len(trajectories)
            while curr != -1 and not visited[curr]:
                visited[curr] = True
                pred_traj_id[curr] = tid
                chain.append(int(curr))
                curr = int(succ_match[curr])
                if curr >= 0 and active_mask is not None and not active_mask[curr]:
                    curr = -1
            trajectories.append(chain)

    for u in range(num_nodes):
        if not visited[u]:
            chain = []
            curr = u
            tid = len(trajectories)
            while curr != -1 and not visited[curr]:
                visited[curr] = True
                pred_traj_id[curr] = tid
                chain.append(int(curr))
                curr = int(succ_match[curr])
                if curr >= 0 and active_mask is not None and not active_mask[curr]:
                    curr = -1
            trajectories.append(chain)

    return pred_traj_id, trajectories


def _compute_exact_idtp_by_components(
    gt_groups: Dict[int, List[int]],
    pred_groups: Dict[int, List[int]],
    overlap_counts: Dict[Tuple[int, int], int],
    *,
    return_matches: bool = False,
) -> int | Tuple[int, Set[Tuple[int, int]]]:
    """Solve exact bipartite trajectory-to-identity assignment decomposed by connected components."""
    g_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    p_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for (g, p), w in overlap_counts.items():
        g_adj[g].append((p, w))
        p_adj[p].append((g, w))

    visited_g: Set[int] = set()
    visited_p: Set[int] = set()
    total_idtp = 0
    assigned_pairs: Set[Tuple[int, int]] = set()

    for g_start in g_adj:
        if g_start in visited_g:
            continue
        if len(g_adj[g_start]) == 1:
            p_only, w_only = g_adj[g_start][0]
            if len(p_adj[p_only]) == 1:
                visited_g.add(g_start)
                visited_p.add(p_only)
                total_idtp += w_only
                assigned_pairs.add((g_start, p_only))
                continue

        comp_g: List[int] = []
        comp_p: List[int] = []
        queue_g = [g_start]
        visited_g.add(g_start)
        while queue_g:
            curr_g = queue_g.pop()
            comp_g.append(curr_g)
            for nxt_p, _ in g_adj[curr_g]:
                if nxt_p not in visited_p:
                    visited_p.add(nxt_p)
                    comp_p.append(nxt_p)
                    for nxt_g, _ in p_adj[nxt_p]:
                        if nxt_g not in visited_g:
                            visited_g.add(nxt_g)
                            queue_g.append(nxt_g)

        if len(comp_g) == 1:
            best_p, best_w = max(g_adj[comp_g[0]], key=lambda pair: pair[1])
            total_idtp += best_w
            assigned_pairs.add((comp_g[0], best_p))
        elif len(comp_p) == 1:
            best_g, best_w = max(p_adj[comp_p[0]], key=lambda pair: pair[1])
            total_idtp += best_w
            assigned_pairs.add((best_g, comp_p[0]))
        else:
            g_idx_map = {g: i for i, g in enumerate(comp_g)}
            p_idx_map = {p: j for j, p in enumerate(comp_p)}
            cost_mat = np.zeros((len(comp_g), len(comp_p)), dtype=np.float64)
            for cg in comp_g:
                gi = g_idx_map[cg]
                for cp, w in g_adj[cg]:
                    pj = p_idx_map[cp]
                    cost_mat[gi, pj] = -float(w)
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            total_idtp += int(round(-cost_mat[row_ind, col_ind].sum()))
            assigned_pairs.update(
                (comp_g[i], comp_p[j]) for i, j in zip(row_ind, col_ind) if cost_mat[i, j] < 0
            )

    return (total_idtp, assigned_pairs) if return_matches else total_idtp


def compute_trajectory_metrics(
    gt_vid: np.ndarray,
    gt_succ: np.ndarray,
    pred_succ: np.ndarray,
    is_black_hole: Optional[np.ndarray] = None,
    clean_pred_succ: Optional[np.ndarray] = None,
    corrupted_pred_succ: Optional[np.ndarray] = None,
    oracle_pred_succ: Optional[np.ndarray] = None,
    *,
    gt_valid_mask: Optional[np.ndarray] = None,
    pred_active_mask: Optional[np.ndarray] = None,
    affected_source_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Evaluate trajectory associations over a fixed observation cohort (`IDF1`, `IDP`, `IDR`,
    `Edge_F1`, `GraphScore`, `TrajectoryBreaks`, and Cascade Recovery Rate `CRR`).
    """
    gt_vid = np.asarray(gt_vid)
    if gt_vid.ndim != 1:
        raise ValueError("gt_vid must be a one-dimensional array")
    num_nodes = len(gt_vid)

    def checked_mask(value: Optional[np.ndarray], name: str, default: bool) -> np.ndarray:
        if value is None:
            return np.full(num_nodes, default, dtype=bool)
        arr = np.asarray(value, dtype=bool)
        if arr.shape != (num_nodes,):
            raise ValueError(f"{name} must have shape ({num_nodes},)")
        return arr

    def checked_succ(value: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(value)
        if arr.shape != (num_nodes,) or arr.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer array of shape ({num_nodes},)")
        if np.any(arr < -1) or np.any(arr >= num_nodes):
            raise ValueError(f"{name} contains an invalid successor index")
        used = arr[arr >= 0]
        if len(np.unique(used)) != len(used):
            raise ValueError(f"{name} violates one-to-one target capacity")
        return arr

    gt_succ = checked_succ(gt_succ, "gt_succ")
    pred_succ = checked_succ(pred_succ, "pred_succ")
    valid = checked_mask(gt_valid_mask, "gt_valid_mask", True)
    active = checked_mask(pred_active_mask, "pred_active_mask", True)
    defective = checked_mask(is_black_hole, "is_black_hole", False)
    pred_tid, _ = extract_trajectories_from_matching(num_nodes, pred_succ, active)

    def edge_set(succ: np.ndarray, node_mask: np.ndarray) -> Set[Tuple[int, int]]:
        return {
            (u, int(v))
            for u, v in enumerate(succ)
            if node_mask[u] and v >= 0 and node_mask[int(v)]
        }

    gt_edges = edge_set(gt_succ, valid)
    pred_edges = edge_set(pred_succ, active)
    correct_edges = gt_edges & pred_edges
    tp_edges = len(correct_edges)
    fp_edges = len(pred_edges - gt_edges)
    fn_edges = len(gt_edges - pred_edges)
    edge_prec = tp_edges / max(1, tp_edges + fp_edges)
    edge_rec = tp_edges / max(1, tp_edges + fn_edges)
    edge_f1 = 2 * tp_edges / max(1, 2 * tp_edges + fp_edges + fn_edges)

    gt_groups: Dict[int, List[int]] = defaultdict(list)
    pred_groups: Dict[int, List[int]] = defaultdict(list)
    overlap_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for idx in range(num_nodes):
        if valid[idx]:
            gt_groups[int(gt_vid[idx])].append(idx)
        if active[idx]:
            pred_groups[int(pred_tid[idx])].append(idx)
            if valid[idx]:
                overlap_counts[(int(gt_vid[idx]), int(pred_tid[idx]))] += 1
    idtp_res = _compute_exact_idtp_by_components(
        gt_groups, pred_groups, overlap_counts, return_matches=True
    )
    assert isinstance(idtp_res, tuple)
    idtp, assigned_pairs = idtp_res
    total_gt_nodes = int(valid.sum())
    total_pred_nodes = int(active.sum())
    idfn = total_gt_nodes - idtp
    idfp = total_pred_nodes - idtp
    idf1 = 2 * idtp / max(1, total_gt_nodes + total_pred_nodes)
    association_sum = sum(
        overlap * overlap / (len(gt_groups[g]) + len(pred_groups[p]) - overlap)
        for (g, p), overlap in overlap_counts.items()
    )
    association = association_sum / max(1, total_gt_nodes)
    broken_edges = {
        (u, v)
        for u, v in gt_edges
        if pred_tid[u] < 0 or pred_tid[v] < 0 or pred_tid[u] != pred_tid[v]
    }
    broken_vids = {int(gt_vid[u]) for u, _ in broken_edges}
    defect_nodes = valid & defective
    defect_edges = {(u, v) for u, v in gt_edges if defective[u] or defective[v]}
    defect_idtp = sum(
        1
        for idx in np.flatnonzero(defect_nodes & active)
        if (int(gt_vid[idx]), int(pred_tid[idx])) in assigned_pairs
    )

    unaffected = valid & ~defective
    subgroup_gt: Dict[int, List[int]] = defaultdict(list)
    subgroup_pred: Dict[int, List[int]] = defaultdict(list)
    subgroup_overlap: Dict[Tuple[int, int], int] = defaultdict(int)
    for idx in np.flatnonzero(unaffected):
        g = int(gt_vid[idx])
        subgroup_gt[g].append(int(idx))
        if active[idx]:
            p = int(pred_tid[idx])
            subgroup_pred[p].append(int(idx))
            subgroup_overlap[(g, p)] += 1
    unaffected_idtp = int(
        _compute_exact_idtp_by_components(subgroup_gt, subgroup_pred, subgroup_overlap)
    )
    unaffected_denominator = int(unaffected.sum()) + int((unaffected & active).sum())

    metrics: Dict[str, float] = {
        "IDF1": float(100 * idf1),
        "IDP": float(100 * idtp / max(1, total_pred_nodes)),
        "IDR": float(100 * idtp / max(1, total_gt_nodes)),
        "IDTP": int(idtp),
        "IDFP": int(idfp),
        "IDFN": int(idfn),
        "GT_Observations": total_gt_nodes,
        "Pred_Observations": total_pred_nodes,
        "GraphScore": float(100 * np.sqrt(edge_f1 * association)),
        "AssociationJaccard": float(100 * association),
        "Edge_F1": float(100 * edge_f1),
        "Edge_Precision": float(100 * edge_prec),
        "Edge_Recall": float(100 * edge_rec),
        "TrajectoryBreaks": int(len(broken_edges)),
        "TrajectoryBreakRate": float(100 * len(broken_edges) / max(1, len(gt_edges))),
        "Corrupted_Traj_Count": int(len(broken_vids)),
        "Corrupted_Traj_Pct": float(100 * len(broken_vids) / max(1, len(gt_groups))),
        "DefectIncidentFalseEdges": sum(
            1 for u, v in pred_edges - gt_edges if defective[u] or defective[v]
        ),
        "Unaffected_IDF1": float(200 * unaffected_idtp / max(1, unaffected_denominator)),
        "Defect_Observations": int(defect_nodes.sum()),
        "Defect_Retention": float(100 * (defect_nodes & active).sum() / max(1, defect_nodes.sum())),
        "Defect_IDR": float(100 * defect_idtp / max(1, defect_nodes.sum())),
        "Defect_Edge_Recall": float(100 * len(defect_edges & pred_edges) / max(1, len(defect_edges))),
    }
    if clean_pred_succ is not None and corrupted_pred_succ is not None:
        clean_succ = checked_succ(clean_pred_succ, "clean_pred_succ")
        corrupt_succ = checked_succ(corrupted_pred_succ, "corrupted_pred_succ")
        lost_edges = (gt_edges & edge_set(clean_succ, valid)) - edge_set(corrupt_succ, valid)
        metrics["CRR"] = float(100 * len(lost_edges & pred_edges) / len(lost_edges)) if lost_edges else 100.0
        metrics["CRR_Lost_True_Edges"] = len(lost_edges)
    else:
        metrics["CRR"] = 0.0
        metrics["CRR_Lost_True_Edges"] = 0
    if oracle_pred_succ is not None:
        oracle = checked_succ(oracle_pred_succ, "oracle_pred_succ")
        effective_pred = np.full(num_nodes, -1, dtype=np.int64)
        for u, v in pred_edges:
            effective_pred[u] = v
        agree = effective_pred == oracle
        metrics["Oracle_Consistency"] = float(100 * agree[valid].sum() / max(1, valid.sum()))
        affected = None
        if affected_source_mask is not None:
            affected = checked_mask(affected_source_mask, "affected_source_mask", False)
        elif corrupted_pred_succ is not None:
            before = checked_succ(corrupted_pred_succ, "corrupted_pred_succ")
            affected = (before != oracle) | (before != effective_pred)
        if affected is not None:
            affected = affected & valid
            count = int(affected.sum())
            metrics["Oracle_Affected_Sources"] = count
            metrics["Oracle_Affected_Consistency"] = (
                float(100 * agree[affected].sum() / count) if count else 100.0
            )
    return metrics


def evaluate_pipeline(
    result: PipelineExecutionResult,
    gt_data: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Summarize trajectory chains, stage latency/memory telemetry, and optional accuracy metrics."""
    final_succ = result.transit_refresh.repaired_succ
    _, trajectories = extract_trajectories_from_matching(result.num_nodes, final_succ)
    bytes_per_sighting = (
        float(result.fsi.fsi_extra_memory_bytes) / float(max(1, result.num_nodes))
        if result.num_nodes > 0
        else 0.0
    )

    summary: Dict[str, Any] = {
        "num_nodes": result.num_nodes,
        "verification_mode": result.verification_mode,
        "num_trajectories": len(trajectories),
        "matched_links": int(np.sum(final_succ >= 0)),
        "selected_for_review": len(result.verification.selected_edges),
        "certified_bad_nodes": len(result.certified_bad_nodes),
        "certified_bad_edges": len(result.certified_bad_edges),
        "fsi_bytes_per_sighting": round(bytes_per_sighting, 2),
        "fsi_memory_overhead_pct": round(result.fsi.fsi_memory_overhead_pct, 2),
        "fsi_build_overhead_pct": round(result.fsi.fsi_build_overhead_pct, 2),
        "base_build_time_ms": round(result.fsi.base_build_time_ms, 3),
        "fsi_extra_time_ms": round(result.fsi.fsi_extra_time_ms, 3),
        "selection_time_ms": round(result.verification.selection_time_ms, 3),
        "ivm_latency_ms": round(result.ivm_repair.total_latency_ms, 3),
        "refresh_latency_ms": round(result.transit_refresh.refresh_latency_ms, 3),
        "num_probes_extracted": int(result.transit_refresh.num_probes_extracted),
        "corridors_calibrated_pct": round(result.transit_refresh.corridors_calibrated_pct, 2),
        "secondary_cascades_repaired": int(result.transit_refresh.secondary_cascades_repaired),
    }

    if result.retirement is not None:
        summary["retired_prefix_nodes"] = int(len(result.retirement.retired_indices))
        summary["active_window_nodes"] = int(len(result.retirement.active_indices))

    if gt_data is not None and "gt_vid" in gt_data and "gt_succ" in gt_data:
        corrupted_ref = gt_data.get("corrupted_pred_succ", result.fsi.succ_match)
        acc = compute_trajectory_metrics(
            gt_vid=gt_data["gt_vid"],
            gt_succ=gt_data["gt_succ"],
            pred_succ=final_succ,
            is_black_hole=gt_data.get("is_black_hole"),
            clean_pred_succ=gt_data.get("clean_pred_succ"),
            corrupted_pred_succ=corrupted_ref,
            oracle_pred_succ=gt_data.get("oracle_pred_succ"),
            gt_valid_mask=gt_data.get("gt_valid_mask"),
            pred_active_mask=gt_data.get("pred_active_mask"),
        )
        summary["IDF1"] = round(acc["IDF1"], 2)
        summary["IDP"] = round(acc["IDP"], 2)
        summary["IDR"] = round(acc["IDR"], 2)
        summary["Edge_F1"] = round(acc["Edge_F1"], 2)
        summary["GraphScore"] = round(acc["GraphScore"], 2)
        summary["TrajectoryBreaks"] = int(acc["TrajectoryBreaks"])
        if "clean_pred_succ" in gt_data:
            summary["CRR"] = round(acc["CRR"], 2)

    return summary
