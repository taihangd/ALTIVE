"""
ALTIVE Stage 1: Fallback Slack Index (FSI) and Base Trajectory Materializer.

Implements:
1. Exact minimum-cost one-to-one bipartite trajectory matching with dummy threshold.
2. Compact Fallback Slack Index storing matched links, Top-k_fb forward backup links
   (`fb_targets`, `fb_costs`, `fb_corridors`), and CSR reverse backup links
   (`rev_indptr`, `rev_sources`, `rev_costs`, `rev_corridors`) in half-precision costs
   and uint32 corridor tags.
3. Prefix retirement (`retire_stream_prefix`) for bounded-memory continuous streaming.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml


_VALID_REFRESH_MODES = {"two_pass", "two_pass_refresh", "none"}


@dataclass
class TrajectoryWorkload:
    """Input container for cross-camera sighting streams and candidate CSR graphs."""

    name: str
    num_nodes: int
    num_cameras: int
    embedding_dim: int
    timestamps: np.ndarray
    camera_ids: np.ndarray
    embeddings: np.ndarray
    cand_indptr: np.ndarray
    cand_indices: np.ndarray
    cand_time_cost: np.ndarray
    cand_branch_rel: np.ndarray
    cand_dt: Optional[np.ndarray] = None
    cand_expected_dt: Optional[np.ndarray] = None
    gt_vid: Optional[np.ndarray] = None
    gt_succ: Optional[np.ndarray] = None
    gt_pred: Optional[np.ndarray] = None
    is_black_hole: Optional[np.ndarray] = None
    metadata: Dict[str, object] = field(default_factory=dict)


class AltiveConfig:
    """Unified configuration for ALTIVE Stages 1--4."""

    def __init__(
        self,
        k_fb: int = 5,
        alpha: float = 0.55,
        dummy_cost: float = 0.36,
        budget_ratio: float = 0.02,
        tau_s: float = 0.08,
        lambda_cov: float = 0.12,
        h_max: int = 6,
        delta_max: float = 0.35,
        refresh_mode: str = "two_pass",
        nominal_window_sec: float = 22.5,
    ) -> None:
        self.k_fb = int(k_fb)
        self.alpha = float(alpha)
        self.dummy_cost = float(dummy_cost)
        self.budget_ratio = float(budget_ratio)
        self.tau_s = float(tau_s)
        self.lambda_cov = float(lambda_cov)
        self.h_max = int(h_max)
        self.delta_max = float(delta_max)
        self.refresh_mode = str(refresh_mode)
        self.nominal_window_sec = float(nominal_window_sec)
        self._validate()

    def _validate(self) -> None:
        if self.k_fb < 1:
            raise ValueError(f"k_fb must be >= 1, got {self.k_fb}")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {self.alpha}")
        if self.dummy_cost <= 0.0:
            raise ValueError(f"dummy_cost must be > 0.0, got {self.dummy_cost}")
        if not (0.0 <= self.budget_ratio <= 1.0):
            raise ValueError(f"budget_ratio must be in [0.0, 1.0], got {self.budget_ratio}")
        if self.tau_s <= 0.0:
            raise ValueError(f"tau_s must be > 0.0, got {self.tau_s}")
        if self.lambda_cov < 0.0:
            raise ValueError(f"lambda_cov must be >= 0.0, got {self.lambda_cov}")
        if self.h_max < 1:
            raise ValueError(f"h_max must be >= 1, got {self.h_max}")
        if self.delta_max < 0.0:
            raise ValueError(f"delta_max must be >= 0.0, got {self.delta_max}")
        if self.refresh_mode not in _VALID_REFRESH_MODES:
            raise ValueError(
                f"refresh_mode must be in {sorted(_VALID_REFRESH_MODES)}, got {self.refresh_mode!r}"
            )
        if self.nominal_window_sec <= 0.0:
            raise ValueError(f"nominal_window_sec must be > 0.0, got {self.nominal_window_sec}")

    @classmethod
    def from_yaml(cls, path: str) -> "AltiveConfig":
        """Load ALTIVE configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        fsi_cfg = raw.get("fsi", {})
        hv_cfg = raw.get("hub_verification", {})
        ivm_cfg = raw.get("bounded_ivm", {})
        tr_cfg = raw.get("transit_refresh", {})
        return cls(
            k_fb=int(fsi_cfg.get("k_fb", 5)),
            alpha=float(fsi_cfg.get("alpha", 0.55)),
            dummy_cost=float(fsi_cfg.get("dummy_cost", 0.36)),
            budget_ratio=float(hv_cfg.get("budget_ratio", 0.02)),
            tau_s=float(hv_cfg.get("tau_s", 0.08)),
            lambda_cov=float(hv_cfg.get("lambda_cov", 0.12)),
            h_max=int(ivm_cfg.get("h_max", 6)),
            delta_max=float(ivm_cfg.get("delta_max", 0.35)),
            refresh_mode=str(tr_cfg.get("mode", "two_pass")),
            nominal_window_sec=float(tr_cfg.get("nominal_window_sec", 22.5)),
        )


@dataclass
class FallbackSlackIndex:
    """Compact zero-redundancy representation of the Fallback Slack Index (FSI)."""

    num_nodes: int
    k_fb: int
    dummy_cost: float
    succ_match: np.ndarray          # int32 (N,), succ_match[u] = v or -1
    pred_match: np.ndarray          # int32 (N,), pred_match[v] = u or -1
    match_cost: np.ndarray          # float32 (N,), cost of (u, succ_match[u]) or dummy_cost
    fb_targets: np.ndarray          # int32 (N, k_fb), -1 if fewer than k_fb active candidates
    fb_costs: np.ndarray            # float16 (N, k_fb), candidate transition cost c(u, v)
    fb_corridors: np.ndarray        # uint32 (N, k_fb), road corridor tag
    rev_indptr: np.ndarray          # int32 (N + 1,)
    rev_sources: np.ndarray         # int32 (nnz,)
    rev_costs: np.ndarray           # float16 (nnz,)
    rev_corridors: np.ndarray       # uint32 (nnz,)
    base_build_time_ms: float
    fsi_extra_time_ms: float
    fsi_build_overhead_pct: float
    base_memory_bytes: int
    fsi_extra_memory_bytes: int
    fsi_memory_overhead_pct: float

    def compute_fb_gaps(self) -> np.ndarray:
        """Compute forward fallback cost slacks on the fly without storing a separate array."""
        costs_f32 = self.fb_costs.astype(np.float32)
        ref_min = np.minimum(self.match_cost[:, None], costs_f32[:, :1])
        gaps = np.maximum(0.0, costs_f32 - ref_min)
        return np.where(self.fb_targets >= 0, gaps, np.float32(self.dummy_cost))


def compute_candidate_edge_costs(
    workload: TrajectoryWorkload,
    alpha: float = 0.55,
) -> np.ndarray:
    """
    Vectorized computation of composite transition costs c(u, v) for gated candidate edges:
      c(u, v) = alpha * (1 - <f_u, f_v>) + (1 - alpha) * c_time(u, v)
    """
    emb = workload.embeddings
    num_nodes = workload.num_nodes
    counts = np.diff(workload.cand_indptr)
    u_indices = np.repeat(np.arange(num_nodes, dtype=np.int32), counts)
    v_indices = workload.cand_indices

    m_edges = len(v_indices)
    dots = np.empty(m_edges, dtype=np.float32)
    chunk_size = 32768
    for s_idx in range(0, m_edges, chunk_size):
        e_idx = min(s_idx + chunk_size, m_edges)
        dots[s_idx:e_idx] = np.sum(
            emb[u_indices[s_idx:e_idx]] * emb[v_indices[s_idx:e_idx]], axis=1
        )
    vis_cost = np.clip(1.0 - dots, 0.0, 2.0)
    if isinstance(getattr(workload, "metadata", None), dict):
        workload.metadata["cand_vis_cost"] = vis_cost
    return (alpha * vis_cost + (1.0 - alpha) * workload.cand_time_cost).astype(np.float32)


def _solve_bipartite_matching_from_csr(
    num_nodes: int,
    cand_indptr: np.ndarray,
    cand_indices: np.ndarray,
    edge_costs: np.ndarray,
    dummy_cost: float = 0.36,
    active_node_mask: Optional[np.ndarray] = None,
    forbidden_edges: Optional[Set[Tuple[int, int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve exact minimum-cost one-to-one bipartite matching across the gated candidate graph
    by decomposing into connected bipartite components and invoking `linear_sum_assignment`.
    """
    succ_match = np.full(num_nodes, -1, dtype=np.int32)
    pred_match = np.full(num_nodes, -1, dtype=np.int32)
    match_cost = np.full(num_nodes, dummy_cost, dtype=np.float32)

    m_edges = len(cand_indices)
    if m_edges == 0 or num_nodes == 0:
        return succ_match, pred_match, match_cost

    counts = np.diff(cand_indptr)
    u_all = np.repeat(np.arange(num_nodes, dtype=np.int32), counts)
    valid_e = edge_costs < dummy_cost
    if active_node_mask is not None:
        valid_e &= active_node_mask[u_all] & active_node_mask[cand_indices]

    act_pos = np.flatnonzero(valid_e)
    if len(act_pos) == 0:
        return succ_match, pred_match, match_cost

    act_u = u_all[act_pos].tolist()
    act_v = cand_indices[act_pos].tolist()
    act_c = edge_costs[act_pos].tolist()

    u_to_v: Dict[int, List[Tuple[int, float]]] = {}
    v_to_u: Dict[int, List[int]] = {}

    if forbidden_edges:
        for u, v, c in zip(act_u, act_v, act_c):
            if (u, v) in forbidden_edges:
                continue
            u_to_v.setdefault(u, []).append((v, c))
            v_to_u.setdefault(v, []).append(u)
    else:
        for u, v, c in zip(act_u, act_v, act_c):
            u_to_v.setdefault(u, []).append((v, c))
            v_to_u.setdefault(v, []).append(u)

    visited_u: Set[int] = set()
    visited_v: Set[int] = set()

    for u_root in u_to_v:
        if u_root in visited_u:
            continue
        comp_u: List[int] = []
        comp_v: List[int] = []
        q_u = [u_root]
        visited_u.add(u_root)

        while q_u:
            cu = q_u.pop()
            comp_u.append(cu)
            for (nv, _) in u_to_v.get(cu, []):
                if nv not in visited_v:
                    visited_v.add(nv)
                    comp_v.append(nv)
                    for nu in v_to_u.get(nv, []):
                        if nu not in visited_u:
                            visited_u.add(nu)
                            q_u.append(nu)

        n_u = len(comp_u)
        n_v = len(comp_v)
        if n_u == 1 and n_v == 1:
            u_id = comp_u[0]
            v_id = comp_v[0]
            best_c = min(c_val for (_, c_val) in u_to_v[u_id])
            if best_c < dummy_cost:
                succ_match[u_id] = v_id
                pred_match[v_id] = u_id
                match_cost[u_id] = best_c
            continue

        mat = np.full((n_u, n_v + n_u), dummy_cost + 10.0, dtype=np.float64)
        v_map = {v_id: j for j, v_id in enumerate(comp_v)}
        for i, u_id in enumerate(comp_u):
            mat[i, n_v + i] = dummy_cost
            for (v_id, c_val) in u_to_v[u_id]:
                j = v_map[v_id]
                if c_val < mat[i, j]:
                    mat[i, j] = c_val

        row_ind, col_ind = linear_sum_assignment(mat)
        for i, j in zip(row_ind, col_ind):
            u_id = comp_u[i]
            if j < n_v:
                v_id = comp_v[j]
                c_val = float(mat[i, j])
                if c_val < dummy_cost:
                    succ_match[u_id] = v_id
                    pred_match[v_id] = u_id
                    match_cost[u_id] = c_val

    return succ_match, pred_match, match_cost


def _validated_corridor_ids(values: np.ndarray) -> np.ndarray:
    """Preserve distinct nonnegative corridor tags within uint32 range."""
    values = np.asarray(values)
    if values.dtype.kind not in "iu":
        raise ValueError("corridor IDs must be integers")
    if values.size and (np.any(values < 0) or np.any(values > np.iinfo(np.uint32).max)):
        raise ValueError("corridor IDs must lie in the uint32 range")
    return values.astype(np.uint32, copy=False)


def _build_reverse_fsi_csr(
    num_nodes: int,
    fb_targets: np.ndarray,
    fb_costs: np.ndarray,
    fb_corridors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build compact CSR reverse fallback index (`rev_indptr`, `rev_sources`, `rev_costs`, `rev_corridors`)."""
    valid_mask = fb_targets >= 0
    src_rows, slot_cols = np.where(valid_mask)
    if len(src_rows) == 0:
        return (
            np.zeros(num_nodes + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float16),
            np.zeros(0, dtype=np.uint32),
        )
    dst_nodes = fb_targets[src_rows, slot_cols]
    flat_costs = fb_costs[src_rows, slot_cols]
    flat_corridors = fb_corridors[src_rows, slot_cols]

    sort_idx = np.argsort(dst_nodes, kind="mergesort")
    rev_sources = src_rows[sort_idx].astype(np.int32)
    rev_costs = flat_costs[sort_idx].astype(np.float16, copy=False)
    rev_corridors = flat_corridors[sort_idx].astype(np.uint32, copy=False)
    counts = np.bincount(dst_nodes, minlength=num_nodes)
    rev_indptr = np.empty(num_nodes + 1, dtype=np.int32)
    rev_indptr[0] = 0
    np.cumsum(counts, out=rev_indptr[1:])
    return rev_indptr, rev_sources, rev_costs, rev_corridors


def build_fsi(
    workload: TrajectoryWorkload,
    k_fb: int = 5,
    alpha: Optional[float] = None,
    dummy_cost: Optional[float] = None,
    active_node_mask: Optional[np.ndarray] = None,
    forbidden_edges: Optional[Set[Tuple[int, int]]] = None,
    config: Optional[AltiveConfig] = None,
) -> Tuple[FallbackSlackIndex, np.ndarray]:
    """
    Execute base one-to-one trajectory materialization and construct the compact
    Fallback Slack Index (FSI) with Top-k_fb forward and reverse CSR backup links.
    """
    meta = getattr(workload, "metadata", None) or {}
    if config is not None:
        k_fb = int(config.k_fb)
        alpha = float(config.alpha)
        dummy_cost = float(config.dummy_cost)
    if alpha is None:
        alpha = float(meta.get("recommended_alpha", 0.55))
    if dummy_cost is None:
        dummy_cost = float(meta.get("recommended_dummy_cost", 0.36))
    if k_fb < 1:
        raise ValueError(f"k_fb must be >= 1, got {k_fb}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if dummy_cost <= 0.0:
        raise ValueError(f"dummy_cost must be > 0.0, got {dummy_cost}")
    num_nodes = workload.num_nodes

    t0 = time.perf_counter()
    edge_costs = compute_candidate_edge_costs(workload=workload, alpha=alpha)
    succ_match, pred_match, match_cost = _solve_bipartite_matching_from_csr(
        num_nodes=num_nodes,
        cand_indptr=workload.cand_indptr,
        cand_indices=workload.cand_indices,
        edge_costs=edge_costs,
        dummy_cost=dummy_cost,
        active_node_mask=active_node_mask,
        forbidden_edges=forbidden_edges,
    )
    t1 = time.perf_counter()
    base_build_time_ms = (t1 - t0) * 1000.0

    t2 = time.perf_counter()
    dummy_f16 = np.float16(min(dummy_cost, 65500.0))
    max_feasible_f16 = (
        np.nextafter(dummy_f16, np.float16(-np.inf))
        if float(dummy_f16) >= float(dummy_cost)
        else dummy_f16
    )
    fb_targets = np.full((num_nodes, k_fb), -1, dtype=np.int32)
    fb_costs = np.full((num_nodes, k_fb), dummy_f16, dtype=np.float16)
    fb_corridors = np.zeros((num_nodes, k_fb), dtype=np.uint32)

    indptr = workload.cand_indptr
    indices = workload.cand_indices
    branches = _validated_corridor_ids(workload.cand_branch_rel)
    degs = np.diff(indptr)
    unique_degs = np.unique(degs)

    infeasible_mask = edge_costs >= dummy_cost
    has_infeasible = bool(np.any(infeasible_mask))
    has_masking = bool(has_infeasible or (active_node_mask is not None) or forbidden_edges)

    fsi_edge_costs = edge_costs
    if has_masking:
        fsi_edge_costs = edge_costs.copy()
        invalid_sentinel = np.float32(np.inf)
        if has_infeasible:
            fsi_edge_costs[infeasible_mask] = invalid_sentinel
        if active_node_mask is not None:
            inactive_target_mask = ~active_node_mask[indices]
            fsi_edge_costs[inactive_target_mask] = invalid_sentinel
            inactive_sources = np.flatnonzero(~active_node_mask)
            for u_inact in inactive_sources:
                fsi_edge_costs[indptr[u_inact] : indptr[u_inact + 1]] = invalid_sentinel
        if forbidden_edges:
            for (u_forb, v_forb) in forbidden_edges:
                if 0 <= u_forb < num_nodes:
                    s_u, e_u = int(indptr[u_forb]), int(indptr[u_forb + 1])
                    for idx_e in range(s_u, e_u):
                        if int(indices[idx_e]) == v_forb:
                            fsi_edge_costs[idx_e] = invalid_sentinel

    for d_val in unique_degs:
        d = int(d_val)
        if d <= 0:
            continue
        u_group = np.flatnonzero(degs == d).astype(np.int32)
        starts = indptr[u_group]
        idx_2d = starts[:, None] + np.arange(d, dtype=np.int32)[None, :]
        costs_2d = fsi_edge_costs[idx_2d]

        m = min(k_fb, d)
        if d <= m:
            order_2d = np.argsort(costs_2d, axis=1)
        else:
            part_2d = np.argpartition(costs_2d, m - 1, axis=1)[:, :m]
            part_costs = np.take_along_axis(costs_2d, part_2d, axis=1)
            sub_order = np.argsort(part_costs, axis=1)
            order_2d = np.take_along_axis(part_2d, sub_order, axis=1)

        chosen_flat = starts[:, None] + order_2d
        sorted_cands = indices[chosen_flat]
        sorted_costs_f32 = fsi_edge_costs[chosen_flat]
        raw_br = branches[chosen_flat]
        sorted_br = raw_br.astype(np.uint32, copy=False)
        if has_masking:
            masked_slots = ~np.isfinite(sorted_costs_f32)
            sorted_cands = np.where(masked_slots, -1, sorted_cands).astype(np.int32)
            quant_f16 = np.minimum(
                np.minimum(sorted_costs_f32, 65500.0).astype(np.float16), max_feasible_f16
            )
            sorted_costs_f16 = np.where(masked_slots, dummy_f16, quant_f16)
            sorted_br = np.where(masked_slots, 0, sorted_br).astype(np.uint32)
        else:
            sorted_costs_f16 = np.minimum(
                np.minimum(sorted_costs_f32, 65500.0).astype(np.float16), max_feasible_f16
            )

        if m == k_fb:
            fb_targets[u_group] = sorted_cands
            fb_costs[u_group] = sorted_costs_f16
            fb_corridors[u_group] = sorted_br
        else:
            fb_targets[u_group, :m] = sorted_cands
            fb_costs[u_group, :m] = sorted_costs_f16
            fb_corridors[u_group, :m] = sorted_br

    if num_nodes > 0:
        has_m = succ_match >= 0
        m_slots = (fb_targets == succ_match[:, None]) & has_m[:, None]
        found_m = np.any(m_slots, axis=1)
        if np.any(found_m):
            found_rows = np.flatnonzero(found_m)
            slot_idx = np.argmax(m_slots[found_rows], axis=1)
            match_cost[found_rows] = fb_costs[found_rows, slot_idx].astype(np.float32)

    rev_indptr, rev_sources, rev_costs, rev_corridors = _build_reverse_fsi_csr(
        num_nodes=num_nodes,
        fb_targets=fb_targets,
        fb_costs=fb_costs,
        fb_corridors=fb_corridors,
    )
    t3 = time.perf_counter()
    fsi_extra_time_ms = (t3 - t2) * 1000.0
    fsi_build_overhead_pct = (fsi_extra_time_ms / max(1e-3, base_build_time_ms)) * 100.0

    base_memory_bytes = int(
        workload.embeddings.nbytes
        + workload.timestamps.nbytes
        + workload.camera_ids.nbytes
        + workload.cand_indptr.nbytes
        + workload.cand_indices.nbytes
        + workload.cand_time_cost.nbytes
        + workload.cand_branch_rel.nbytes
        + edge_costs.nbytes
        + succ_match.nbytes
        + pred_match.nbytes
        + match_cost.nbytes
    )
    for name in ("cand_dt", "cand_expected_dt"):
        array = getattr(workload, name, None)
        if array is not None:
            base_memory_bytes += int(array.nbytes)
    fsi_extra_memory_bytes = int(
        fb_targets.nbytes
        + fb_costs.nbytes
        + fb_corridors.nbytes
        + rev_indptr.nbytes
        + rev_sources.nbytes
        + rev_costs.nbytes
        + rev_corridors.nbytes
    )
    fsi_memory_overhead_pct = (fsi_extra_memory_bytes / max(1, base_memory_bytes)) * 100.0

    fsi = FallbackSlackIndex(
        num_nodes=num_nodes,
        k_fb=k_fb,
        dummy_cost=dummy_cost,
        succ_match=succ_match,
        pred_match=pred_match,
        match_cost=match_cost,
        fb_targets=fb_targets,
        fb_costs=fb_costs,
        fb_corridors=fb_corridors,
        rev_indptr=rev_indptr,
        rev_sources=rev_sources,
        rev_costs=rev_costs,
        rev_corridors=rev_corridors,
        base_build_time_ms=float(base_build_time_ms),
        fsi_extra_time_ms=float(fsi_extra_time_ms),
        fsi_build_overhead_pct=float(fsi_build_overhead_pct),
        base_memory_bytes=base_memory_bytes,
        fsi_extra_memory_bytes=fsi_extra_memory_bytes,
        fsi_memory_overhead_pct=float(fsi_memory_overhead_pct),
    )
    return fsi, edge_costs


@dataclass
class StreamRetirementResult:
    """Compact prefix-retirement output for bounded-memory continuous streaming."""

    active_mask: np.ndarray            # bool (N,) mask where timestamps >= horizon_cutoff_ts
    cold_archived_succ: np.ndarray     # int32 (N_retired,) finalized successor IDs for retired prefix
    retired_indices: np.ndarray        # int32 (N_retired,) original indices of retired prefix sightings
    active_indices: np.ndarray         # int32 (N_active,) original indices of retained active sightings
    active_succ: np.ndarray            # int32 (N_active,) remapped active successor indices (-1 if none)
    active_pred: np.ndarray            # int32 (N_active,) remapped active predecessor indices (-1 if none/retired)
    locked_active_targets: np.ndarray  # bool (N_active,) active targets claimed by retired predecessors

    def __iter__(self):
        yield self.active_mask
        yield self.cold_archived_succ
        yield self.active_succ
        yield self.active_pred
        yield self.locked_active_targets


def retire_stream_prefix(
    timestamps: np.ndarray,
    succ_match: np.ndarray,
    pred_match: np.ndarray,
    horizon_cutoff_ts: float,
) -> StreamRetirementResult:
    """
    Commit finalized trajectory links with `timestamps < horizon_cutoff_ts` into compact
    `int32` archival successor slots and return remapped active matching state.
    """
    if not np.isfinite(horizon_cutoff_ts):
        raise ValueError(f"horizon_cutoff_ts must be finite, got {horizon_cutoff_ts}")
    ts = np.asarray(timestamps, dtype=np.float64)
    succ = np.asarray(succ_match, dtype=np.int32)
    pred = np.asarray(pred_match, dtype=np.int32)
    if ts.ndim != 1 or succ.ndim != 1 or pred.ndim != 1:
        raise ValueError("timestamps, succ_match, and pred_match must be 1D arrays")
    n = len(ts)
    if len(succ) != n or len(pred) != n:
        raise ValueError("timestamps, succ_match, and pred_match must have identical length")

    if n == 0:
        empty_b = np.zeros(0, dtype=bool)
        empty_i = np.zeros(0, dtype=np.int32)
        return StreamRetirementResult(
            active_mask=empty_b,
            cold_archived_succ=empty_i.copy(),
            retired_indices=empty_i.copy(),
            active_indices=empty_i.copy(),
            active_succ=empty_i.copy(),
            active_pred=empty_i.copy(),
            locked_active_targets=empty_b.copy(),
        )

    active_mask = ts >= float(horizon_cutoff_ts)
    retired_mask = ~active_mask
    retired_indices = np.flatnonzero(retired_mask).astype(np.int32)
    active_indices = np.flatnonzero(active_mask).astype(np.int32)
    cold_archived_succ = succ[retired_indices].astype(np.int32, copy=True)

    n_act = len(active_indices)
    old_to_active = np.full(n, -1, dtype=np.int32)
    old_to_active[active_indices] = np.arange(n_act, dtype=np.int32)

    act_succ_old = succ[active_indices]
    valid_act_succ = (act_succ_old >= 0) & (act_succ_old < n)
    safe_succ_old = np.where(valid_act_succ, act_succ_old, 0)
    active_succ = np.where(valid_act_succ, old_to_active[safe_succ_old], -1).astype(np.int32)

    act_pred_old = pred[active_indices]
    valid_act_pred = (act_pred_old >= 0) & (act_pred_old < n)
    safe_pred_old = np.where(valid_act_pred, act_pred_old, 0)
    locked_active_targets = valid_act_pred & retired_mask[safe_pred_old]
    active_pred = np.where(
        valid_act_pred & (~locked_active_targets), old_to_active[safe_pred_old], -1
    ).astype(np.int32)

    return StreamRetirementResult(
        active_mask=active_mask,
        cold_archived_succ=cold_archived_succ,
        retired_indices=retired_indices,
        active_indices=active_indices,
        active_succ=active_succ,
        active_pred=active_pred,
        locked_active_targets=locked_active_targets,
    )
