"""Sighting stream, candidate CSR graph, verifier, and optional ground-truth loaders."""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Set, Tuple
import numpy as np

from altive.fsi_index import TrajectoryWorkload


_REQUIRED_STREAM_KEYS = (
    "timestamps",
    "camera_ids",
    "embeddings",
    "cand_indptr",
    "cand_indices",
    "cand_time_cost",
    "cand_branch_rel",
)

_AUTOV_KEYS = (
    "node_part_emb",
    "node_forensic",
    "node_anom_score",
    "autov_pair_w1",
    "autov_pair_b1",
    "autov_pair_w2",
    "autov_pair_b2",
    "autov_pair_mean",
    "autov_pair_std",
)


def load_stream(
    stream_npz_path: str,
    name: str = "stream",
) -> TrajectoryWorkload:
    """Load an unlabeled cross-camera sighting stream and gated candidate CSR graph from `.npz`."""
    with np.load(stream_npz_path, allow_pickle=False) as raw:
        missing = [k for k in _REQUIRED_STREAM_KEYS if k not in raw.files]
        if missing:
            raise ValueError(f"Stream archive {stream_npz_path!r} is missing required arrays: {missing}")

        timestamps = raw["timestamps"].astype(np.float64)
        camera_ids = raw["camera_ids"].astype(np.int32)
        embeddings = raw["embeddings"].astype(np.float32)
        cand_indptr = raw["cand_indptr"].astype(np.int32)
        cand_indices = raw["cand_indices"].astype(np.int32)
        cand_time_cost = raw["cand_time_cost"].astype(np.float32)
        cand_branch_rel = raw["cand_branch_rel"].copy()
        cand_dt = raw["cand_dt"].astype(np.float32) if "cand_dt" in raw.files else None
        cand_expected_dt = (
            raw["cand_expected_dt"].astype(np.float32) if "cand_expected_dt" in raw.files else None
        )
        metadata: Dict[str, object] = {}
        for meta_key in ("sigma_tau_sec", "recommended_alpha", "recommended_dummy_cost"):
            if meta_key in raw.files:
                metadata[meta_key] = float(np.asarray(raw[meta_key]).reshape(-1)[0])

    return TrajectoryWorkload(
        name=name,
        num_nodes=len(timestamps),
        num_cameras=int(np.max(camera_ids)) + 1 if len(camera_ids) > 0 else 0,
        embedding_dim=int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        timestamps=timestamps,
        camera_ids=camera_ids,
        embeddings=embeddings,
        cand_indptr=cand_indptr,
        cand_indices=cand_indices,
        cand_time_cost=cand_time_cost,
        cand_branch_rel=cand_branch_rel,
        cand_dt=cand_dt,
        cand_expected_dt=cand_expected_dt,
        metadata=metadata,
    )


def resolve_verifier(
    stream_npz_path: str,
    embeddings: np.ndarray,
    verifier_npz_path: str = "",
) -> Tuple[
    Optional[Callable[[int, int], Tuple[bool, bool, bool]]],
    Optional[Set[Tuple[int, int]]],
    Optional[Set[int]],
    str,
]:
    """
    Resolve external or embedded verification signals for budgeted link inspection:
      1. Explicit `verifier_npz_path` or embedded `certified_bad_nodes` / `certified_bad_edges`
      2. Embedded or external `AutoV` stripe + forensic MLP head (`threshold = 0.50`)
      3. Embedded or external `node_anom_score` / `node_anom_flag`
      4. Conservative unlabeled high-contention hub fallback when no verifier archive is supplied.
    """
    target_path = verifier_npz_path if verifier_npz_path else stream_npz_path
    src_tag = "verifier_npz" if verifier_npz_path else "stream_npz"

    with np.load(target_path, allow_pickle=False) as v_src:
        files = set(v_src.files)

        if "certified_bad_nodes" in files or "certified_bad_edges" in files:
            bad_nodes: Set[int] = (
                {int(x) for x in np.asarray(v_src["certified_bad_nodes"]).ravel().tolist()}
                if "certified_bad_nodes" in files
                else set()
            )
            bad_edges: Set[Tuple[int, int]] = set()
            if "certified_bad_edges" in files:
                arr_e = np.asarray(v_src["certified_bad_edges"])
                if arr_e.ndim == 2 and arr_e.shape[1] == 2:
                    bad_edges = {(int(u), int(v)) for u, v in arr_e.tolist()}
            return None, bad_edges, bad_nodes, f"{src_tag}_precertified"

        if all(k in files for k in _AUTOV_KEYS):
            part_f32 = v_src["node_part_emb"].astype(np.float32)
            for_f32 = v_src["node_forensic"].astype(np.float32)
            prob_node = v_src["node_anom_score"].astype(np.float32)
            wp1 = v_src["autov_pair_w1"].astype(np.float32)
            bp1 = v_src["autov_pair_b1"].astype(np.float32)
            wp2 = v_src["autov_pair_w2"].astype(np.float32)
            bp2 = v_src["autov_pair_b2"].astype(np.float32)
            p_mean = v_src["autov_pair_mean"].astype(np.float32)
            p_std = v_src["autov_pair_std"].astype(np.float32)
            thresh = float(v_src["autov_threshold"]) if "autov_threshold" in files else 0.50
            pair_disabled = (not np.any(wp1)) and (not np.any(wp2))

            def _autov_verifier(u: int, v: int) -> Tuple[bool, bool, bool]:
                if pair_disabled:
                    u_bad = bool(float(prob_node[u]) >= thresh)
                    v_bad = bool(float(prob_node[v]) >= thresh)
                    return u_bad, v_bad, bool(u_bad or v_bad)
                s_cos = np.sum(part_f32[u] * part_f32[v], axis=1)
                g_cos = float(np.sum(embeddings[u] * embeddings[v]))
                x_raw = np.concatenate([s_cos, [g_cos], for_f32[u], for_f32[v]])
                x_std = (x_raw - p_mean) / p_std
                hidden = np.maximum(0.0, wp1 @ x_std + bp1)
                logit = float((wp2 @ hidden + bp2)[0])
                p_bad = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
                if p_bad < thresh:
                    return False, False, False
                pu = float(prob_node[u])
                pv = float(prob_node[v])
                u_bad = bool(pu >= thresh and pu >= pv)
                v_bad = bool(pv >= thresh and pv > pu)
                return u_bad, v_bad, bool(u_bad or v_bad)

            return _autov_verifier, None, None, f"{src_tag}_autov_head"

        if "node_anom_score" in files or "node_anom_flag" in files:
            thresh = float(v_src["autov_threshold"]) if "autov_threshold" in files else 0.50
            if "node_anom_score" in files:
                scores = v_src["node_anom_score"].astype(np.float32)
                flags = scores >= thresh
            else:
                flags = v_src["node_anom_flag"].astype(bool)

            def _node_score_verifier(u: int, v: int) -> Tuple[bool, bool, bool]:
                ub = bool(flags[u])
                vb = bool(flags[v])
                return ub, vb, bool(ub or vb)

            return _node_score_verifier, None, None, f"{src_tag}_node_anomaly"

    return None, None, None, "unlabeled_high_confidence_fallback"


def load_ground_truth(npz_path: str) -> Optional[Dict[str, np.ndarray]]:
    """Load optional evaluation ground-truth arrays (`gt_vid`, `gt_succ`, etc.) if available."""
    if not npz_path:
        return None
    with np.load(npz_path, allow_pickle=False) as raw:
        if "gt_vid" not in raw.files or "gt_succ" not in raw.files:
            return None
        gt_data: Dict[str, np.ndarray] = {
            "gt_vid": raw["gt_vid"].astype(np.int32),
            "gt_succ": raw["gt_succ"].astype(np.int32),
        }
        optional_keys = (
            "is_black_hole",
            "clean_pred_succ",
            "corrupted_pred_succ",
            "oracle_pred_succ",
            "gt_valid_mask",
            "pred_active_mask",
        )
        for key in optional_keys:
            if key in raw.files:
                gt_data[key] = raw[key].copy()
        return gt_data


def generate_demo_stream(
    num_platoons: int = 24,
    platoon_size: int = 6,
    num_cameras: int = 6,
    embedding_dim: int = 64,
    num_hubs: int = 6,
    seed: int = 42,
) -> Tuple[TrajectoryWorkload, Callable[[int, int], Tuple[bool, bool, bool]], Dict[str, np.ndarray]]:
    """Build a self-contained synthetic signalized-corridor sighting stream for quick CLI testing."""
    rng = np.random.default_rng(seed)
    records = []
    vid = 0
    for p in range(num_platoons):
        t_base = p * 90.0
        vids_p = [vid + j for j in range(platoon_size)]
        vid += platoon_size
        shared_dir = rng.normal(size=(1, embedding_dim)).astype(np.float32)
        shared_dir /= np.maximum(1e-8, np.linalg.norm(shared_dir, axis=1, keepdims=True))
        id_embs = rng.normal(size=(platoon_size, embedding_dim)).astype(np.float32)
        id_embs /= np.maximum(1e-8, np.linalg.norm(id_embs, axis=1, keepdims=True))
        base_embs = 0.72 * shared_dir + 0.69 * id_embs
        base_embs /= np.maximum(1e-8, np.linalg.norm(base_embs, axis=1, keepdims=True))
        for cam in range(num_cameras):
            for j in range(platoon_size):
                ts = t_base + cam * 40.0 + j * 2.2 + float(rng.normal(0.0, 0.20))
                emb = base_embs[j] + 0.05 * rng.normal(size=embedding_dim).astype(np.float32)
                emb /= max(1e-8, float(np.linalg.norm(emb)))
                records.append((ts, cam, vids_p[j], emb, False))

    hub_embs = rng.normal(size=(num_hubs, embedding_dim)).astype(np.float32)
    hub_embs /= np.maximum(1e-8, np.linalg.norm(hub_embs, axis=1, keepdims=True))
    for h in range(num_hubs):
        p_idx = (h * 4) % max(1, num_platoons)
        ts_h = p_idx * 90.0 - 0.05
        records.append((ts_h, 0, vid + h, hub_embs[h], True))

    records.sort(key=lambda r: (r[0], r[1]))
    n = len(records)
    timestamps = np.array([r[0] for r in records], dtype=np.float64)
    camera_ids = np.array([r[1] for r in records], dtype=np.int32)
    gt_vid = np.array([r[2] for r in records], dtype=np.int32)
    embeddings = np.stack([r[3] for r in records], axis=0).astype(np.float32)
    is_bh = np.array([r[4] for r in records], dtype=bool)

    # Set degraded hubs near lead target across conflicting branches so they trigger platoon cascades
    for u in np.flatnonzero(is_bh):
        win = np.flatnonzero((camera_ids == 1) & (timestamps - timestamps[u] >= 25.0) & (timestamps - timestamps[u] <= 58.0))
        if len(win) >= 3:
            c_vec = 0.99 * embeddings[win[0]] + 0.14 * embeddings[win[1]] + 0.14 * embeddings[win[2]]
            c_vec /= max(1e-8, float(np.linalg.norm(c_vec)))
            embeddings[u] = c_vec

    gt_succ = np.full(n, -1, dtype=np.int32)
    last_by_vid: Dict[int, int] = {}
    for idx in range(n):
        if is_bh[idx]:
            continue
        v_id = int(gt_vid[idx])
        if v_id in last_by_vid:
            gt_succ[last_by_vid[v_id]] = idx
        last_by_vid[v_id] = idx

    indptr = [0]
    indices, t_costs, branches, dts, exp_dts = [], [], [], [], []
    for u in range(n):
        cu, tu = int(camera_ids[u]), float(timestamps[u])
        for v in range(u + 1, n):
            dt = float(timestamps[v]) - tu
            if dt > 62.0:
                break
            cv = int(camera_ids[v])
            if cv == cu + 1 and 24.0 <= dt <= 62.0:
                indices.append(v)
                dts.append(dt)
                exp_dts.append(40.0)
                t_costs.append(abs(dt - 40.0) / 8.0)
                branches.append((cu * 3 + (v % 3 if is_bh[u] else 0)) % 4)
        indptr.append(len(indices))

    wl = TrajectoryWorkload(
        name="demo_signalized_stream",
        num_nodes=n,
        num_cameras=num_cameras,
        embedding_dim=embedding_dim,
        timestamps=timestamps,
        camera_ids=camera_ids,
        embeddings=embeddings,
        cand_indptr=np.asarray(indptr, dtype=np.int32),
        cand_indices=np.asarray(indices, dtype=np.int32),
        cand_time_cost=np.asarray(t_costs, dtype=np.float32),
        cand_branch_rel=np.asarray(branches, dtype=np.int32),
        cand_dt=np.asarray(dts, dtype=np.float32),
        cand_expected_dt=np.asarray(exp_dts, dtype=np.float32),
        metadata={"sigma_tau_sec": 8.0},
    )

    def verifier_fn(u_i: int, v_i: int) -> Tuple[bool, bool, bool]:
        ub = bool(is_bh[u_i])
        vb = bool(is_bh[v_i])
        eb = ub or vb or (int(gt_vid[u_i]) != int(gt_vid[v_i]))
        return ub, vb, eb

    gt_data = {"gt_vid": gt_vid, "gt_succ": gt_succ, "is_black_hole": is_bh}
    return wl, verifier_fn, gt_data
