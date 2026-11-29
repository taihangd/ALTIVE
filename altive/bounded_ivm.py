"""
ALTIVE Stage 3: Bounded Alternating Incremental View Maintenance (`bounded_ivm.py`).

Traces local alternating augmenting paths with vacated-target lookahead, capped 2-/3-edge
local cycle uncrossing, and exact small closed-component repair over the Fallback Slack Index (FSI)
bounded by hop limit `h_max` and fallback slack threshold `delta_max`.
Provides millisecond-level incremental maintenance for:
  (a) Certified Hub and Bad-Link Quarantine Repair (`run_bounded_ivm`)
  (b) Localized Corridor Transit-Cost FSI Refresh (`refresh_corridor_transit_fsi`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from .fsi_index import (
    AltiveConfig,
    FallbackSlackIndex,
    TrajectoryWorkload,
    _build_reverse_fsi_csr,
    _validated_corridor_ids,
)


@dataclass
class IVMRepairResult:
    """Telemetry and updated matching state from Bounded Alternating IVM."""

    repaired_succ: np.ndarray
    repaired_pred: np.ndarray
    repaired_cost: np.ndarray
    total_latency_ms: float
    per_update_latency_ms: float
    num_updates_triggered: int
    total_edges_modified: int
    cascade_hop_lengths: List[int]
    max_hop_observed: int
    mean_hop_length: float
    metadata: Dict[str, object] = field(default_factory=dict)


def _cancel_local_fsi_cycles(
    touched_u: Set[int],
    succ: np.ndarray,
    pred: np.ndarray,
    m_cost: np.ndarray,
    rev_indptr: np.ndarray,
    rev_sources: np.ndarray,
    isolated_nodes: Set[int],
    dummy_cost: float,
    h_max: int,
    get_slots_fn: Callable[[int], List[Tuple[int, float]]],
    max_passes: int = 8,
    diagnostics: Optional[Dict[str, object]] = None,
    extra_rev_fn: Optional[Callable[[int], int]] = None,
) -> int:
    """Run capped 1-/2-/3-edge local cycle and path uncrossing over stored FSI slots."""
    if max_passes < 1:
        raise ValueError("max_passes must be positive")
    info = diagnostics if diagnostics is not None else {}
    info.update(
        performed=False,
        converged=False,
        cap_hit=False,
        passes_used=0,
        improvement_tolerance=1e-5,
        source_ids=[],
    )
    if not touched_u or h_max < 2:
        return 0

    def _best_closure_for(
        slots_u: List[Tuple[int, float]],
        vacated_v1: int,
        forbid_v_a: int,
        forbid_v_b: int = -2,
    ) -> Tuple[int, float]:
        for (v_s, c_s) in slots_u:
            if v_s == forbid_v_a or v_s == forbid_v_b:
                continue
            if v_s == vacated_v1 or int(pred[v_s]) == -1:
                return v_s, c_s
        return -1, dummy_cost

    def _enqueue_target_competitors(v_tgt: int, dst_set: Set[int], freed_only: bool = False) -> None:
        if v_tgt >= 0 and v_tgt not in isolated_nodes:
            if freed_only and int(pred[v_tgt]) != -1:
                return
            s_i, e_i = int(rev_indptr[v_tgt]), int(rev_indptr[v_tgt + 1])
            for u_c in rev_sources[s_i:e_i].tolist():
                if u_c not in isolated_nodes:
                    dst_set.add(u_c)
            if extra_rev_fn is not None:
                u_ex = extra_rev_fn(v_tgt)
                if u_ex >= 0 and u_ex not in isolated_nodes:
                    dst_set.add(u_ex)

    seed_set: Set[int] = {u for u in touched_u if u not in isolated_nodes}
    for u_init in list(seed_set):
        v_init = int(succ[u_init])
        if v_init >= 0 and int(pred[v_init]) == -1:
            _enqueue_target_competitors(v_init, seed_set)

    slots_map: Dict[int, List[Tuple[int, float]]] = {}

    def _slots(u_node: int) -> List[Tuple[int, float]]:
        res_s = slots_map.get(u_node)
        if res_s is None:
            res_s = get_slots_fn(u_node)
            slots_map[u_node] = res_s
        return res_s

    active_queue = sorted(seed_set)
    discovered = set(seed_set)
    verified_clean: Set[int] = set()
    edges_modified = 0
    eps_tol = 1e-5

    for _pass in range(max_passes):
        info["performed"] = True
        info["passes_used"] = _pass + 1
        next_dirty: Set[int] = set()
        pass_made_move = False

        for u1 in active_queue:
            if u1 in isolated_nodes:
                verified_clean.add(u1)
                continue
            slots1 = _slots(u1)
            if not slots1:
                verified_clean.add(u1)
                continue

            v1 = int(succ[u1])
            c1 = float(m_cost[u1])

            best_f_v = -1
            best_f_c = c1 - eps_tol
            for (v_s, c_s) in slots1:
                if c_s >= best_f_c:
                    break
                if v_s != v1 and int(pred[v_s]) == -1:
                    best_f_c = c_s
                    best_f_v = v_s
                    break
            if best_f_v >= 0:
                pass_made_move = True
                if v1 >= 0:
                    if int(pred[v1]) == u1:
                        pred[v1] = -1
                    _enqueue_target_competitors(v1, next_dirty, freed_only=True)
                succ[u1] = best_f_v
                pred[best_f_v] = u1
                m_cost[u1] = best_f_c
                edges_modified += 1
                next_dirty.add(u1)
                continue

            best_2_delta = -eps_tol
            best_2_move: Optional[Tuple[int, float, int, int, float]] = None
            for (v2, c12) in slots1:
                if v2 == v1:
                    continue
                u2 = int(pred[v2])
                if u2 < 0 or u2 == u1 or u2 in isolated_nodes:
                    continue
                c2 = float(m_cost[u2])
                slots2 = _slots(u2)
                min_c2 = slots2[0][1] if slots2 else dummy_cost
                if (c12 - c1) + (min_c2 - c2) >= best_2_delta:
                    continue
                v2_new, c2_new = _best_closure_for(slots2, v1, v2)
                delta_2 = (c12 - c1) + (c2_new - c2)
                if delta_2 < best_2_delta:
                    best_2_delta = delta_2
                    best_2_move = (v2, c12, u2, v2_new, c2_new)

            if best_2_move is not None:
                pass_made_move = True
                v2, c12, u2, v2_new, c2_new = best_2_move
                if v1 >= 0 and int(pred[v1]) == u1:
                    pred[v1] = -1
                pred[v2] = -1
                succ[u1] = v2
                pred[v2] = u1
                m_cost[u1] = c12
                succ[u2] = v2_new
                m_cost[u2] = c2_new
                if v2_new >= 0:
                    pred[v2_new] = u2
                if v1 >= 0 and int(pred[v1]) == -1:
                    _enqueue_target_competitors(v1, next_dirty, freed_only=True)
                edges_modified += 2 if v2_new >= 0 else 1
                next_dirty.add(u1)
                next_dirty.add(u2)
                continue

            if h_max < 3:
                verified_clean.add(u1)
                continue

            best_3_delta = -eps_tol
            best_3_move: Optional[Tuple[int, float, int, int, float, int, int, float]] = None
            for (v2, c12) in slots1:
                if v2 == v1:
                    continue
                u2 = int(pred[v2])
                if u2 < 0 or u2 == u1 or u2 in isolated_nodes:
                    continue
                c2 = float(m_cost[u2])
                d12_base = (c12 - c1) - c2
                slots2 = _slots(u2)
                for (v3, c23) in slots2:
                    if v3 == v2 or v3 == v1:
                        continue
                    u3 = int(pred[v3])
                    if u3 < 0 or u3 == u1 or u3 == u2 or u3 in isolated_nodes:
                        continue
                    c3 = float(m_cost[u3])
                    slots3 = _slots(u3)
                    min_c3 = slots3[0][1] if slots3 else dummy_cost
                    if d12_base + c23 + (min_c3 - c3) >= best_3_delta:
                        continue
                    v3_new, c3_new = _best_closure_for(slots3, v1, v2, v3)
                    delta_3 = d12_base + c23 + (c3_new - c3)
                    if delta_3 < best_3_delta:
                        best_3_delta = delta_3
                        best_3_move = (v2, c12, u2, v3, c23, u3, v3_new, c3_new)

            if best_3_move is not None:
                pass_made_move = True
                v2, c12, u2, v3, c23, u3, v3_new, c3_new = best_3_move
                if v1 >= 0 and int(pred[v1]) == u1:
                    pred[v1] = -1
                pred[v2] = -1
                pred[v3] = -1
                succ[u1] = v2
                pred[v2] = u1
                m_cost[u1] = c12
                succ[u2] = v3
                pred[v3] = u2
                m_cost[u2] = c23
                succ[u3] = v3_new
                m_cost[u3] = c3_new
                if v3_new >= 0:
                    pred[v3_new] = u3
                if v1 >= 0 and int(pred[v1]) == -1:
                    _enqueue_target_competitors(v1, next_dirty, freed_only=True)
                edges_modified += 3 if v3_new >= 0 else 2
                next_dirty.update((u1, u2, u3))
            else:
                verified_clean.add(u1)

        if pass_made_move:
            verified_clean.clear()
            discovered.update(next_dirty)
            active_queue = sorted(next_dirty)
        else:
            unverified = discovered - verified_clean
            if not unverified:
                info["converged"] = True
                break
            active_queue = sorted(unverified)

    info["cap_hit"] = not bool(info["converged"])
    info["source_ids"] = sorted(discovered)

    return edges_modified


def _solve_small_retained_components(
    seeds: Set[int],
    succ: np.ndarray,
    pred: np.ndarray,
    m_cost: np.ndarray,
    rev_indptr: np.ndarray,
    rev_sources: np.ndarray,
    isolated_nodes: Set[int],
    dummy_cost: float,
    get_slots_fn: Callable[[int], List[Tuple[int, float]]],
    extra_rev_fn: Optional[Callable[[int], int]] = None,
) -> Tuple[int, int]:
    """Solve closed retained components with at most three sources exactly."""
    examined: Set[int] = set()
    row_dict_cache: Dict[int, Dict[int, float]] = {}
    changed = 0
    certified = 0

    def _row_dict(u_node: int) -> Dict[int, float]:
        rd = row_dict_cache.get(u_node)
        if rd is None:
            rd = dict(get_slots_fn(u_node))
            row_dict_cache[u_node] = rd
        return rd

    for seed in sorted(seeds):
        if seed in examined or seed in isolated_nodes:
            continue
        comp = {seed}
        queue = [seed]
        rows: Dict[int, Dict[int, float]] = {}
        targets: Set[int] = set()
        closed = True
        while queue and closed:
            u = queue.pop()
            row = _row_dict(u)
            rows[u] = row
            current = int(succ[u])
            if current >= 0 and current not in row:
                closed = False
                break
            for v in row:
                targets.add(v)
                owner = int(pred[v])
                if owner >= 0 and owner not in comp:
                    comp.add(owner)
                    if len(comp) > 3:
                        closed = False
                        break
                    queue.append(owner)
            if not closed:
                break
            for v in row:
                lo, hi = int(rev_indptr[v]), int(rev_indptr[v + 1])
                rev_cands = rev_sources[lo:hi].tolist()
                if extra_rev_fn is not None:
                    u_ex = extra_rev_fn(v)
                    if u_ex >= 0:
                        rev_cands.append(u_ex)
                for other in rev_cands:
                    if other not in comp and other not in isolated_nodes and v in _row_dict(other):
                        comp.add(other)
                        if len(comp) > 3:
                            closed = False
                            break
                        queue.append(other)
                if not closed:
                    break
        examined.update(comp)
        if not closed:
            continue
        sources = sorted(comp)
        m = len(sources)
        old_cost = 0.0
        for u in sources:
            current = int(succ[u])
            old_cost += dummy_cost if current < 0 else rows[u][current]

        if len(targets) <= 16:
            opts = [[(-1, dummy_cost)] + sorted(rows[u].items()) for u in sources]
            best_cost = old_cost + 1.0
            best_choice: Tuple[int, ...] = ()
            best_choice_costs: Tuple[float, ...] = ()
            if m == 1:
                for v0, c0 in opts[0]:
                    if c0 < best_cost:
                        best_cost = c0
                        best_choice = (v0,)
                        best_choice_costs = (c0,)
            elif m == 2:
                for v0, c0 in opts[0]:
                    if c0 >= best_cost:
                        continue
                    for v1, c1 in opts[1]:
                        if v0 >= 0 and v1 == v0:
                            continue
                        tot = c0 + c1
                        if tot < best_cost:
                            best_cost = tot
                            best_choice = (v0, v1)
                            best_choice_costs = (c0, c1)
            else:
                for v0, c0 in opts[0]:
                    if c0 >= best_cost:
                        continue
                    for v1, c1 in opts[1]:
                        if v0 >= 0 and v1 == v0:
                            continue
                        c01 = c0 + c1
                        if c01 >= best_cost:
                            continue
                        for v2, c2 in opts[2]:
                            if v2 >= 0 and (v2 == v0 or v2 == v1):
                                continue
                            tot = c01 + c2
                            if tot < best_cost:
                                best_cost = tot
                                best_choice = (v0, v1, v2)
                                best_choice_costs = (c0, c1, c2)
            new_cost = float(best_cost)
            assert new_cost <= old_cost + 1e-12
            certified += 1
            if new_cost >= old_cost:
                continue
            previous = {u: int(succ[u]) for u in sources}
            for u, v in previous.items():
                if v >= 0:
                    assert int(pred[v]) == u
                    pred[v] = -1
            for u, v, c_assigned in zip(sources, best_choice, best_choice_costs):
                succ[u] = v
                m_cost[u] = c_assigned
                if v >= 0:
                    assert int(pred[v]) == -1
                    pred[v] = u
                changed += int(previous[u] != v)
        else:
            target_list = sorted(targets)
            target_col = {v: j for j, v in enumerate(target_list)}
            nt = len(target_list)
            costs = np.full((m, nt + m), np.inf, dtype=np.float64)
            for i, u in enumerate(sources):
                costs[i, nt + i] = dummy_cost
                for v, c in rows[u].items():
                    costs[i, target_col[v]] = c
            row_ids, col_ids = linear_sum_assignment(costs)
            new_cost = float(costs[row_ids, col_ids].sum())
            assert new_cost <= old_cost + 1e-12
            certified += 1
            if new_cost >= old_cost:
                continue
            previous = {u: int(succ[u]) for u in sources}
            for u, v in previous.items():
                if v >= 0:
                    assert int(pred[v]) == u
                    pred[v] = -1
            for i, j in zip(row_ids.tolist(), col_ids.tolist()):
                u = sources[i]
                v = target_list[j] if j < nt else -1
                succ[u] = v
                m_cost[u] = costs[i, j]
                if v >= 0:
                    assert int(pred[v]) == -1
                    pred[v] = u
                changed += int(previous[u] != v)
    return changed, certified


def run_bounded_ivm(
    fsi: FallbackSlackIndex,
    certified_bad_edges: Set[Tuple[int, int]],
    certified_bad_nodes: Optional[Set[int]] = None,
    h_max: int = 6,
    delta_max: float = 0.35,
    work_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    re_evaluate_edges: Optional[Set[Tuple[int, int]]] = None,
    re_evaluate_raw_costs: Optional[Dict[Tuple[int, int], float]] = None,
    newly_viable_sources: Optional[Set[int]] = None,
    config: Optional[AltiveConfig] = None,
) -> IVMRepairResult:
    """
    Execute Bounded Alternating IVM on the FSI to quarantine verified bad hubs and links,
    reconnecting displaced sightings via lookahead augmenting walks, local cycle uncrossing,
    and exact closed `<= 3`-source component repair.
    """
    if config is not None:
        h_max = int(config.h_max)
        delta_max = float(config.delta_max)
    if h_max < 1:
        raise ValueError(f"h_max must be >= 1, got {h_max}")
    if delta_max < 0.0:
        raise ValueError(f"delta_max must be >= 0.0, got {delta_max}")

    api_t0 = time.perf_counter()
    if work_state is None:
        succ = fsi.succ_match.copy()
        pred = fsi.pred_match.copy()
        m_cost = fsi.match_cost.copy()
    else:
        succ, pred, m_cost = work_state

    t0 = time.perf_counter()
    num_nodes = fsi.num_nodes
    dummy_cost = float(fsi.dummy_cost)

    fb_targets = fsi.fb_targets
    fb_costs: np.ndarray = fsi.fb_costs
    rev_indptr = fsi.rev_indptr
    rev_sources = fsi.rev_sources
    init_succ = fsi.succ_match
    init_pred = fsi.pred_match
    init_cost = fsi.match_cost

    isolated_nodes: Set[int] = (
        {int(b) for b in certified_bad_nodes if 0 <= int(b) < num_nodes}
        if certified_bad_nodes is not None
        else set()
    )
    forbidden_edges: Set[Tuple[int, int]] = {
        (int(u_b), int(v_b))
        for (u_b, v_b) in certified_bad_edges
        if 0 <= int(u_b) < num_nodes and 0 <= int(v_b) < num_nodes
    }
    raw_reeval_set: Set[Tuple[int, int]] = (
        {
            (int(u_r), int(v_r))
            for (u_r, v_r) in re_evaluate_edges
            if 0 <= int(u_r) < num_nodes and 0 <= int(v_r) < num_nodes
        }
        if re_evaluate_edges is not None
        else set()
    )
    reeval_set: Set[Tuple[int, int]] = raw_reeval_set - forbidden_edges
    viable_sources: Set[int] = (
        {
            int(u_v)
            for u_v in newly_viable_sources
            if 0 <= int(u_v) < num_nodes and int(u_v) not in isolated_nodes
        }
        if newly_viable_sources is not None
        else set()
    )
    raw_cost_map: Dict[Tuple[int, int], float] = (
        {
            (int(u_rc), int(v_rc)): float(c_rc)
            for (u_rc, v_rc), c_rc in re_evaluate_raw_costs.items()
            if 0 <= int(u_rc) < num_nodes and 0 <= int(v_rc) < num_nodes
        }
        if re_evaluate_raw_costs is not None
        else {}
    )
    dirty_raw_u: Set[int] = set()
    if raw_cost_map:
        copied_fb_costs = False
        for (u_rc, v_rc), c_rc in raw_cost_map.items():
            t_row = fb_targets[u_rc].tolist()
            for slot, v_s in enumerate(t_row):
                if v_s == v_rc:
                    c_f16 = np.float16(min(c_rc, 65500.0))
                    raw_cost_map[(u_rc, v_rc)] = float(c_f16)
                    if abs(float(fb_costs[u_rc, slot]) - float(c_f16)) > 1e-6:
                        if not copied_fb_costs:
                            fb_costs = fb_costs.copy()
                            copied_fb_costs = True
                        fb_costs[u_rc, slot] = c_f16
                        dirty_raw_u.add(int(u_rc))
                    break

    has_excl = bool(isolated_nodes or forbidden_edges)
    row_cache: Dict[int, Tuple[List[int], List[float], float]] = {}

    def _surviving_init_pair(u_node: int) -> Tuple[int, float]:
        if u_node in isolated_nodes:
            return -1, dummy_cost
        v_init = int(init_succ[u_node])
        if v_init < 0 or v_init in isolated_nodes or (u_node, v_init) in forbidden_edges:
            return -1, dummy_cost
        c_init = float(raw_cost_map.get((u_node, v_init), float(init_cost[u_node])))
        if c_init >= dummy_cost:
            return -1, dummy_cost
        return v_init, c_init

    def _extra_rev_source(v_target: int) -> int:
        if v_target < 0 or v_target in isolated_nodes:
            return -1
        u_init = int(init_pred[v_target])
        if u_init < 0 or u_init in isolated_nodes or (u_init, v_target) in forbidden_edges:
            return -1
        if int(init_succ[u_init]) == v_target:
            c_init = float(raw_cost_map.get((u_init, v_target), float(init_cost[u_init])))
            if c_init < dummy_cost:
                return u_init
        return -1

    def _get_row(u_node: int) -> Tuple[List[int], List[float], float]:
        cached = row_cache.get(u_node)
        if cached is not None:
            return cached
        raw_ts = fb_targets[u_node].tolist()
        raw_cs = fb_costs[u_node].tolist()
        v_init, c_init = _surviving_init_pair(u_node)

        if v_init >= 0 and v_init not in raw_ts:
            valid_pairs = [(v_s, float(c_s)) for v_s, c_s in zip(raw_ts, raw_cs) if v_s >= 0]
            valid_pairs.append((v_init, c_init))
            valid_pairs.sort(key=lambda x: x[1])
            ts = [p[0] for p in valid_pairs]
            cs = [p[1] for p in valid_pairs]
        else:
            ts = raw_ts
            cs = [float(c_s) for c_s in raw_cs]

        v0 = ts[0] if ts else -1
        if (
            v0 >= 0
            and (not dirty_raw_u or u_node not in dirty_raw_u)
            and (not has_excl or (v0 not in isolated_nodes and (u_node, v0) not in forbidden_edges))
            and cs[0] < dummy_cost
        ):
            b0 = cs[0]
        else:
            b0 = dummy_cost
            for v_s, c_s in zip(ts, cs):
                if v_s < 0 or v_s in isolated_nodes or (u_node, v_s) in forbidden_edges:
                    continue
                if c_s < b0:
                    b0 = c_s
            b0 = min(b0, dummy_cost)
        out_r = (ts, cs, b0)
        row_cache[u_node] = out_r
        return out_r

    def _slot_cost_if_valid(u_node: int, v_target: int) -> float:
        if (
            u_node in isolated_nodes
            or v_target < 0
            or v_target in isolated_nodes
            or (u_node, v_target) in forbidden_edges
        ):
            return dummy_cost
        v_init, _ = _surviving_init_pair(u_node)
        ts, cs, b0 = _get_row(u_node)
        for v_s, c_s in zip(ts, cs):
            if v_s == v_target:
                if c_s < dummy_cost and (v_s == v_init or (c_s - b0) <= delta_max):
                    return c_s
                return dummy_cost
        return dummy_cost

    freed_targets: List[int] = []
    freed_sources: List[int] = []
    touched_u: Set[int] = set()
    all_vacated_v: List[int] = []
    edges_disconnected = 0

    for b in sorted(isolated_nodes):
        v_old = int(succ[b])
        if v_old >= 0:
            succ[b] = -1
            m_cost[b] = dummy_cost
            edges_disconnected += 1
            if int(pred[v_old]) == b:
                pred[v_old] = -1
                if v_old not in isolated_nodes:
                    freed_targets.append(v_old)
                    all_vacated_v.append(v_old)
        u_old = int(pred[b])
        if u_old >= 0:
            pred[b] = -1
            if int(succ[u_old]) == b:
                succ[u_old] = -1
                m_cost[u_old] = dummy_cost
                edges_disconnected += 1
                if u_old not in isolated_nodes:
                    freed_sources.append(u_old)
                    touched_u.add(u_old)

    for (u_bad, v_bad) in sorted(forbidden_edges):
        if int(succ[u_bad]) == v_bad:
            succ[u_bad] = -1
            m_cost[u_bad] = dummy_cost
            edges_disconnected += 1
            if int(pred[v_bad]) == u_bad:
                pred[v_bad] = -1
            if v_bad not in isolated_nodes:
                freed_targets.append(v_bad)
                all_vacated_v.append(v_bad)
            if u_bad not in isolated_nodes:
                freed_sources.append(u_bad)
                touched_u.add(u_bad)

    cascade_hop_lengths: List[int] = []
    total_edges_modified = 0

    def _vacated_next_step_gain(
        u_first: int,
        visited_u_base: Set[int],
        visited_v_base: Set[int],
    ) -> float:
        v_vac = int(succ[u_first])
        if v_vac < 0 or v_vac in visited_v_base or v_vac in isolated_nodes:
            return 0.0
        s_i, e_i = int(rev_indptr[v_vac]), int(rev_indptr[v_vac + 1])
        rev_list = rev_sources[s_i:e_i].tolist()
        u_ex = _extra_rev_source(v_vac)
        if u_ex >= 0 and u_ex not in rev_list:
            rev_list.append(u_ex)
        best_g = 0.0
        for u_n in rev_list:
            if u_n == u_first or u_n in isolated_nodes or u_n in visited_u_base:
                continue
            c_n = _slot_cost_if_valid(u_n, v_vac)
            if c_n < dummy_cost:
                g_n = float(m_cost[u_n]) - c_n
                if g_n > best_g:
                    best_g = g_n
        return best_g

    for v_start in freed_targets:
        if int(pred[v_start]) != -1 or v_start in isolated_nodes:
            continue
        curr_v = v_start
        hops = 0
        visited_v: Set[int] = {curr_v}
        visited_u: Set[int] = set()

        while hops < h_max and curr_v >= 0 and int(pred[curr_v]) == -1:
            s_in, e_in = int(rev_indptr[curr_v]), int(rev_indptr[curr_v + 1])
            rev_cands_in = rev_sources[s_in:e_in].tolist()
            u_ex_in = _extra_rev_source(curr_v)
            if u_ex_in >= 0 and u_ex_in not in rev_cands_in:
                rev_cands_in.append(u_ex_in)
            cands_here: List[Tuple[int, float, float]] = []

            for u_cand in rev_cands_in:
                if u_cand in isolated_nodes or u_cand in visited_u:
                    continue
                c_uv = _slot_cost_if_valid(u_cand, curr_v)
                if c_uv >= dummy_cost:
                    continue
                step_gain = float(m_cost[u_cand]) - c_uv
                if step_gain > 1e-5:
                    cands_here.append((u_cand, c_uv, step_gain))

            if not cands_here:
                break

            if len(cands_here) == 1 or hops + 1 >= h_max:
                best_u, best_new_cost, _ = max(cands_here, key=lambda x: (x[2], -x[1]))
            else:
                best_u = -1
                best_new_cost = dummy_cost
                best_comb_score = -1e9
                for (u_cand, c_uv, step_gain) in cands_here:
                    look_g = _vacated_next_step_gain(u_cand, visited_u, visited_v)
                    comb_score = step_gain + look_g
                    if comb_score > best_comb_score + 1e-6 or (
                        abs(comb_score - best_comb_score) <= 1e-6 and c_uv < best_new_cost
                    ):
                        best_comb_score = comb_score
                        best_u = u_cand
                        best_new_cost = c_uv

            visited_u.add(best_u)
            touched_u.add(best_u)
            next_v = int(succ[best_u])
            succ[best_u] = curr_v
            pred[curr_v] = best_u
            m_cost[best_u] = best_new_cost
            total_edges_modified += 1
            hops += 1

            if next_v >= 0:
                if int(pred[next_v]) == best_u:
                    pred[next_v] = -1
                all_vacated_v.append(next_v)
                if next_v not in visited_v and next_v not in isolated_nodes:
                    visited_v.add(next_v)
                    curr_v = next_v
                else:
                    break
            else:
                break

        if hops > 0:
            cascade_hop_lengths.append(hops)

    if viable_sources:
        freed_sources.extend(sorted(viable_sources))
        touched_u.update(viable_sources)
    if freed_sources:
        freed_sources = list(dict.fromkeys(freed_sources))

    def _run_forward_augmenting(source_list: List[int]) -> None:
        nonlocal total_edges_modified, edges_disconnected
        for u_start in source_list:
            if int(succ[u_start]) != -1 or u_start in isolated_nodes:
                continue

            curr_u = u_start
            aug_path: List[Tuple[int, int, float]] = []
            visited_u_f: Set[int] = {curr_u}
            visited_v_f: Set[int] = set()
            net_cost_delta = -dummy_cost
            best_prefix_len = 0
            best_prefix_delta = -1e-5
            best_drop_occ = -1

            for _ in range(h_max):
                best_free_v = -1
                best_free_c = dummy_cost
                v_init_cu, _ = _surviving_init_pair(curr_u)
                ts_u, cs_u, base_c0 = _get_row(curr_u)
                for v_cand, c_uv in zip(ts_u, cs_u):
                    if (
                        v_cand < 0
                        or v_cand in isolated_nodes
                        or v_cand in visited_v_f
                        or (curr_u, v_cand) in forbidden_edges
                    ):
                        continue
                    if (
                        c_uv < best_free_c
                        and (v_cand == v_init_cu or (c_uv - base_c0) <= delta_max)
                        and int(pred[v_cand]) == -1
                    ):
                        best_free_v = v_cand
                        best_free_c = c_uv
                        break

                if best_free_v >= 0 and (net_cost_delta + best_free_c < best_prefix_delta):
                    aug_path.append((curr_u, best_free_v, best_free_c))
                    best_prefix_len = len(aug_path)
                    best_prefix_delta = net_cost_delta + best_free_c
                    best_drop_occ = -1
                    break

                v_top = -1
                c_top = dummy_cost
                u_occ = -1
                best_step_net = -1e9
                for v_cand, c_cand in zip(ts_u, cs_u):
                    if (
                        v_cand < 0
                        or v_cand in isolated_nodes
                        or v_cand in visited_v_f
                        or (curr_u, v_cand) in forbidden_edges
                        or c_cand >= dummy_cost
                        or (v_cand != v_init_cu and (c_cand - base_c0) > delta_max)
                    ):
                        continue
                    cand_occ = int(pred[v_cand])
                    if cand_occ >= 0 and cand_occ not in visited_u_f and cand_occ not in isolated_nodes:
                        cand_occ_cost = float(raw_cost_map.get((cand_occ, v_cand), float(m_cost[cand_occ])))
                        step_net = cand_occ_cost - c_cand
                        if step_net > best_step_net + 1e-6 or (
                            abs(step_net - best_step_net) <= 1e-6 and c_cand < c_top
                        ):
                            best_step_net = step_net
                            v_top = v_cand
                            c_top = c_cand
                            u_occ = cand_occ

                if v_top < 0 or u_occ < 0:
                    break

                occ_cost = float(raw_cost_map.get((u_occ, v_top), float(m_cost[u_occ])))
                aug_path.append((curr_u, v_top, c_top))
                net_cost_delta += c_top - occ_cost
                if net_cost_delta + dummy_cost < best_prefix_delta:
                    best_prefix_len = len(aug_path)
                    best_prefix_delta = net_cost_delta + dummy_cost
                    best_drop_occ = u_occ
                visited_v_f.add(v_top)
                visited_u_f.add(u_occ)
                curr_u = u_occ

            if best_prefix_len > 0:
                if best_drop_occ >= 0:
                    touched_u.add(best_drop_occ)
                    old_drop_v = int(succ[best_drop_occ])
                    succ[best_drop_occ] = -1
                    m_cost[best_drop_occ] = dummy_cost
                    if old_drop_v >= 0:
                        edges_disconnected += 1
                        raw_cost_map.pop((best_drop_occ, old_drop_v), None)
                        if int(pred[old_drop_v]) == best_drop_occ:
                            pred[old_drop_v] = -1
                        all_vacated_v.append(old_drop_v)
                for (u_node, v_node, c_val) in aug_path[:best_prefix_len]:
                    touched_u.add(u_node)
                    old_v = int(succ[u_node])
                    if old_v >= 0:
                        raw_cost_map.pop((u_node, old_v), None)
                        if int(pred[old_v]) == u_node:
                            pred[old_v] = -1
                        all_vacated_v.append(old_v)
                    succ[u_node] = v_node
                    pred[v_node] = u_node
                    m_cost[u_node] = c_val
                    total_edges_modified += 1
                cascade_hop_lengths.append(best_prefix_len)

    _run_forward_augmenting(freed_sources)

    post_reeval_freed: List[int] = []
    for (u_r, v_r) in sorted(reeval_set):
        if int(succ[u_r]) != v_r or u_r in isolated_nodes:
            continue
        touched_u.add(u_r)
        old_c_ur = float(raw_cost_map.get((u_r, v_r), float(m_cost[u_r])))
        v_init_ur, _ = _surviving_init_pair(u_r)
        ts_ur, cs_ur, base_ur_c0 = _get_row(u_r)

        ur_alt_cost: Dict[int, float] = {}
        best_static_free_v = -1
        best_static_free_c = dummy_cost
        for v_alt, c_alt in zip(ts_ur, cs_ur):
            if (
                v_alt < 0
                or v_alt == v_r
                or v_alt in isolated_nodes
                or (u_r, v_alt) in forbidden_edges
            ):
                continue
            if c_alt >= dummy_cost or (v_alt != v_init_ur and (c_alt - base_ur_c0) > delta_max):
                continue
            ur_alt_cost[v_alt] = c_alt
            if int(pred[v_alt]) == -1 and c_alt < best_static_free_c:
                best_static_free_v = v_alt
                best_static_free_c = c_alt

        best_total_gain = old_c_ur - best_static_free_c
        best_t = 0
        best_close_v = best_static_free_v
        best_close_c = best_static_free_c

        steps: List[Tuple[int, int, float, int]] = []
        visited_u_r: Set[int] = {u_r}
        visited_v_r: Set[int] = {v_r}
        curr_v = v_r
        cum_gain = 0.0

        while len(steps) < h_max and curr_v >= 0:
            s_in, e_in = int(rev_indptr[curr_v]), int(rev_indptr[curr_v + 1])
            rev_cands_r = rev_sources[s_in:e_in].tolist()
            u_ex_r = _extra_rev_source(curr_v)
            if u_ex_r >= 0 and u_ex_r not in rev_cands_r:
                rev_cands_r.append(u_ex_r)
            best_u = -1
            best_step_gain = -1e9
            best_new_cost = dummy_cost

            for u_cand in rev_cands_r:
                if u_cand in isolated_nodes or u_cand in visited_u_r:
                    continue
                c_uv = _slot_cost_if_valid(u_cand, curr_v)
                if c_uv >= dummy_cost:
                    continue
                u_curr_succ = int(succ[u_cand])
                if u_curr_succ >= 0 and (u_cand, u_curr_succ) in raw_cost_map:
                    curr_u_cost = float(raw_cost_map[(u_cand, u_curr_succ)])
                else:
                    curr_u_cost = float(m_cost[u_cand])
                step_gain = curr_u_cost - c_uv
                if step_gain > best_step_gain:
                    best_step_gain = step_gain
                    best_u = u_cand
                    best_new_cost = c_uv

            if best_u < 0:
                break

            rel_v = int(succ[best_u])
            cum_gain += best_step_gain
            steps.append((best_u, curr_v, best_new_cost, rel_v))
            visited_u_r.add(best_u)

            close_v = best_static_free_v
            close_c = best_static_free_c
            if rel_v >= 0 and rel_v in ur_alt_cost and ur_alt_cost[rel_v] < close_c:
                close_v = rel_v
                close_c = ur_alt_cost[rel_v]

            total_gain_t = cum_gain + (old_c_ur - close_c)
            if total_gain_t > best_total_gain:
                best_total_gain = total_gain_t
                best_t = len(steps)
                best_close_v = close_v
                best_close_c = close_c

            if rel_v >= 0 and rel_v not in visited_v_r and rel_v not in isolated_nodes:
                visited_v_r.add(rel_v)
                curr_v = rel_v
            else:
                break

        if best_total_gain > 1e-5 or old_c_ur >= dummy_cost:
            succ[u_r] = -1
            m_cost[u_r] = dummy_cost
            if int(pred[v_r]) == u_r:
                pred[v_r] = -1
            all_vacated_v.append(v_r)
            raw_cost_map.pop((u_r, v_r), None)
            edges_disconnected += 1

            for (u_step, v_step, c_step, rel_v) in steps[:best_t]:
                touched_u.add(u_step)
                if rel_v >= 0:
                    if int(pred[rel_v]) == u_step:
                        pred[rel_v] = -1
                    all_vacated_v.append(rel_v)
                    raw_cost_map.pop((u_step, rel_v), None)
                succ[u_step] = v_step
                pred[v_step] = u_step
                m_cost[u_step] = c_step
                total_edges_modified += 1

            if best_close_v >= 0:
                succ[u_r] = best_close_v
                pred[best_close_v] = u_r
                m_cost[u_r] = best_close_c
                total_edges_modified += 1
            else:
                post_reeval_freed.append(u_r)

            hops_done = best_t + (1 if best_close_v >= 0 else 0)
            if hops_done > 0:
                cascade_hop_lengths.append(hops_done)
        elif (u_r, v_r) in raw_cost_map:
            m_cost[u_r] = np.float32(old_c_ur)
            raw_cost_map.pop((u_r, v_r), None)

    if post_reeval_freed:
        _run_forward_augmenting(post_reeval_freed)

    for v_vac in all_vacated_v:
        if int(pred[v_vac]) == -1 and v_vac not in isolated_nodes:
            s_i, e_i = int(rev_indptr[v_vac]), int(rev_indptr[v_vac + 1])
            for u_c in rev_sources[s_i:e_i].tolist():
                if u_c not in isolated_nodes and _slot_cost_if_valid(u_c, v_vac) < dummy_cost:
                    touched_u.add(u_c)
            u_ex_v = _extra_rev_source(v_vac)
            if u_ex_v >= 0 and _slot_cost_if_valid(u_ex_v, v_vac) < dummy_cost:
                touched_u.add(u_ex_v)

    t_walks_done = time.perf_counter()
    t_sweeps_done = t_walks_done
    sweep_info: Dict[str, object] = {
        "performed": False,
        "converged": False,
        "cap_hit": False,
        "passes_used": 0,
        "improvement_tolerance": 1e-5,
    }
    exact_components = 0
    if touched_u and h_max >= 2:
        slot_cache: Dict[int, List[Tuple[int, float]]] = {}

        def _get_slots(u_node: int) -> List[Tuple[int, float]]:
            s_list = slot_cache.get(u_node)
            if s_list is None:
                v_init_s, _ = _surviving_init_pair(u_node)
                ts, cs, b0 = _get_row(u_node)
                cand_pairs = [
                    (v_s, c_s)
                    for v_s, c_s in zip(ts, cs)
                    if v_s >= 0
                    and v_s not in isolated_nodes
                    and (u_node, v_s) not in forbidden_edges
                    and c_s < dummy_cost
                    and (v_s == v_init_s or (c_s - b0) <= delta_max)
                ]
                cand_pairs.sort(key=lambda x: x[1])
                s_list = cand_pairs
                slot_cache[u_node] = s_list
            return s_list

        total_edges_modified += _cancel_local_fsi_cycles(
            touched_u=touched_u,
            succ=succ,
            pred=pred,
            m_cost=m_cost,
            rev_indptr=rev_indptr,
            rev_sources=rev_sources,
            isolated_nodes=isolated_nodes,
            dummy_cost=dummy_cost,
            h_max=h_max,
            get_slots_fn=_get_slots,
            max_passes=8,
            diagnostics=sweep_info,
            extra_rev_fn=_extra_rev_source,
        )
        t_sweeps_done = time.perf_counter()
        examined_sources = set(sweep_info.pop("source_ids", []))
        if h_max >= 3:
            extra_changed, exact_components = _solve_small_retained_components(
                examined_sources,
                succ,
                pred,
                m_cost,
                rev_indptr,
                rev_sources,
                isolated_nodes,
                dummy_cost,
                _get_slots,
                extra_rev_fn=_extra_rev_source,
            )
            total_edges_modified += extra_changed
        sweep_info["sources_examined"] = len(examined_sources)

    t1 = time.perf_counter()
    total_latency_ms = (t1 - api_t0) * 1000.0
    num_updates = max(
        1, len(isolated_nodes) + len(forbidden_edges | raw_reeval_set) + len(viable_sources)
    )
    per_update_latency_ms = total_latency_ms / num_updates

    return IVMRepairResult(
        repaired_succ=succ,
        repaired_pred=pred,
        repaired_cost=m_cost,
        total_latency_ms=float(total_latency_ms),
        per_update_latency_ms=float(per_update_latency_ms),
        num_updates_triggered=num_updates,
        total_edges_modified=total_edges_modified,
        cascade_hop_lengths=cascade_hop_lengths,
        max_hop_observed=max(cascade_hop_lengths) if cascade_hop_lengths else 0,
        mean_hop_length=float(np.mean(cascade_hop_lengths)) if cascade_hop_lengths else 0.0,
        metadata={
            "edges_disconnected": edges_disconnected,
            "kernel_latency_ms": float((t1 - t0) * 1000.0),
            "state_setup_latency_ms": float((t0 - api_t0) * 1000.0),
            "walks_latency_ms": float((t_walks_done - t0) * 1000.0),
            "sweeps_latency_ms": float((t_sweeps_done - t_walks_done) * 1000.0),
            "small_comp_latency_ms": float((t1 - t_sweeps_done) * 1000.0),
            "state_copied": work_state is None,
            "local_sweep": sweep_info,
            "exact_small_components": exact_components,
            "objective": "stored_candidate_costs",
        },
    )


def refresh_corridor_transit_fsi(
    workload: TrajectoryWorkload,
    fsi: FallbackSlackIndex,
    affected_cameras: Set[int],
    corrected_time_costs: np.ndarray,
    alpha: float = 0.55,
    h_max: int = 6,
    delta_max: float = 0.35,
    certified_bad_nodes: Optional[Set[int]] = None,
    certified_bad_edges: Optional[Set[Tuple[int, int]]] = None,
    config: Optional[AltiveConfig] = None,
    *,
    changed_edge_mask: Optional[np.ndarray] = None,
    u_all_precomputed: Optional[np.ndarray] = None,
) -> IVMRepairResult:
    """
    Localized Corridor Transit-Cost FSI Refresh:
    Updates FSI backup slot costs strictly on drifted corridors via vectorized slot propagation
    and Top-k_fb lower-bound pruning before invoking Bounded Alternating IVM.
    """
    if config is not None:
        alpha = float(config.alpha)
        h_max = int(config.h_max)
        delta_max = float(config.delta_max)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if h_max < 1:
        raise ValueError(f"h_max must be >= 1, got {h_max}")
    if delta_max < 0.0:
        raise ValueError(f"delta_max must be >= 0.0, got {delta_max}")
    if len(corrected_time_costs) != len(workload.cand_time_cost):
        raise ValueError(
            f"corrected_time_costs length ({len(corrected_time_costs)}) must match "
            f"workload.cand_time_cost length ({len(workload.cand_time_cost)})"
        )

    t0 = time.perf_counter()
    indptr = workload.cand_indptr
    indices = workload.cand_indices
    cam_ids = workload.camera_ids
    dummy_cost = float(fsi.dummy_cost)
    dummy_f16 = np.float16(min(dummy_cost, 65500.0))
    dc_eff = min(dummy_cost, float(dummy_f16)) - 1e-5
    k_fb = int(fsi.k_fb)
    aff_cam_set: Set[int] = {int(c) for c in affected_cameras} if affected_cameras else set()
    aff_cam_list: List[int] = sorted(aff_cam_set)

    isolated_set: Set[int] = (
        {int(b) for b in certified_bad_nodes if 0 <= int(b) < fsi.num_nodes}
        if certified_bad_nodes
        else set()
    )
    bad_edges_set: Set[Tuple[int, int]] = (
        {
            (int(u_b), int(v_b))
            for (u_b, v_b) in certified_bad_edges
            if 0 <= int(u_b) < fsi.num_nodes and 0 <= int(v_b) < fsi.num_nodes
        }
        if certified_bad_edges
        else set()
    )
    bad_by_u: Dict[int, Set[int]] = {}
    for ub, vb in bad_edges_set:
        bad_by_u.setdefault(int(ub), set()).add(int(vb))
    bad_u_lut = np.zeros(fsi.num_nodes, dtype=bool)
    if bad_by_u:
        bad_u_lut[list(bad_by_u.keys())] = True

    iso_lut = np.zeros(fsi.num_nodes, dtype=bool)
    if isolated_set:
        iso_lut[sorted(isolated_set)] = True

    max_cam_id = int(np.max(cam_ids)) if len(cam_ids) > 0 else 0
    aff_cam_lut = np.zeros(
        max(max_cam_id + 1, (max(aff_cam_list) + 1) if aff_cam_list else 1), dtype=bool
    )
    for sc in aff_cam_list:
        if 0 <= sc < len(aff_cam_lut):
            aff_cam_lut[sc] = True

    orig_time_costs = workload.cand_time_cost.astype(np.float32)
    corr_time_costs_f32 = corrected_time_costs.astype(np.float32)
    dt_all = corr_time_costs_f32 - orig_time_costs
    if not aff_cam_list:
        diff_pos = np.zeros(0, dtype=np.int64)
        u_diff = np.zeros(0, dtype=np.int32)
    else:
        if changed_edge_mask is not None and len(changed_edge_mask) == len(dt_all):
            raw_diff_pos = np.flatnonzero(changed_edge_mask)
        else:
            raw_diff_pos = np.flatnonzero(np.abs(dt_all) > 1e-6)
        if len(raw_diff_pos) > 0:
            if u_all_precomputed is not None and len(u_all_precomputed) == len(dt_all):
                raw_u = u_all_precomputed[raw_diff_pos]
            else:
                raw_u = np.searchsorted(indptr[1:], raw_diff_pos, side="right").astype(np.int32)
            raw_v = indices[raw_diff_pos]
            in_aff_scope = aff_cam_lut[cam_ids[raw_u]] | aff_cam_lut[cam_ids[raw_v]]
            diff_pos = raw_diff_pos[in_aff_scope]
            u_diff = raw_u[in_aff_scope]
        else:
            diff_pos = raw_diff_pos
            u_diff = np.zeros(0, dtype=np.int32)

    if len(diff_pos) == 0:
        res = run_bounded_ivm(
            fsi=fsi,
            certified_bad_edges=bad_edges_set,
            certified_bad_nodes=isolated_set if isolated_set else certified_bad_nodes,
            h_max=h_max,
            delta_max=delta_max,
        )
        t1 = time.perf_counter()
        res.total_latency_ms = float((t1 - t0) * 1000.0)
        res.per_update_latency_ms = res.total_latency_ms / max(1, res.num_updates_triggered)
        return res

    v_diff = indices[diff_pos]
    dt_diff = dt_all[diff_pos]

    fb_targets = fsi.fb_targets.copy()
    fb_costs_f32 = fsi.fb_costs.astype(np.float32)
    fb_corridors = fsi.fb_corridors.copy()
    updated_match_cost = fsi.match_cost.copy()

    match_slots = fb_targets[u_diff] == v_diff[:, None]
    in_fsi = np.any(match_slots, axis=1)
    row_idx, col_idx = np.nonzero(match_slots)
    if len(row_idx) > 0:
        fb_costs_f32[u_diff[row_idx], col_idx] += (1.0 - alpha) * dt_diff[row_idx]

    affected_u = np.unique(u_diff)
    aff_degs = indptr[affected_u + 1] - indptr[affected_u]

    kth_fsi_bound = np.where(
        fb_targets[u_diff, -1] >= 0,
        np.max(fb_costs_f32[u_diff], axis=1),
        np.inf,
    )
    can_enter_topk = (
        (~in_fsi)
        & (dt_diff < -1e-5)
        & ((1.0 - alpha) * corr_time_costs_f32[diff_pos] < kth_fsi_bound - 1e-5)
    )
    old_fb_costs_aff = fsi.fb_costs[affected_u].astype(np.float32)
    old_kth_aff = np.where(
        fsi.fb_targets[affected_u, -1] >= 0,
        np.max(old_fb_costs_aff, axis=1),
        np.inf,
    )
    eff_aff_costs = fb_costs_f32[affected_u]
    if isolated_set or bad_edges_set:
        eff_aff_costs = eff_aff_costs.copy()
        if isolated_set:
            sub_t_aff = fb_targets[affected_u]
            bad_slot_mask = iso_lut[affected_u][:, None] | (
                (sub_t_aff >= 0) & iso_lut[np.maximum(0, sub_t_aff)]
            )
            eff_aff_costs = np.where(bad_slot_mask, np.inf, eff_aff_costs)
        if bad_by_u:
            hit_r0 = np.flatnonzero(bad_u_lut[affected_u])
            for r_idx in hit_r0.tolist():
                u_val = int(affected_u[r_idx])
                b_vs0 = bad_by_u[u_val]
                for c_idx in range(k_fb):
                    v_val = int(fb_targets[u_val, c_idx])
                    if v_val >= 0 and v_val in b_vs0:
                        eff_aff_costs[r_idx, c_idx] = np.inf
    new_kth_aff = np.where(
        fb_targets[affected_u, -1] >= 0,
        np.max(eff_aff_costs, axis=1),
        np.inf,
    )
    internal_degraded = (aff_degs > k_fb) & (
        (new_kth_aff > old_kth_aff + 1e-5) | ((~np.isfinite(new_kth_aff)) & np.isfinite(old_kth_aff))
    )
    u_outside = np.union1d(u_diff[can_enter_topk], affected_u[internal_degraded]).astype(np.int32)
    need_rev_rebuild = len(u_outside) > 0
    if need_rev_rebuild:
        branches = _validated_corridor_ids(workload.cand_branch_rel)
        emb = workload.embeddings
        degs_out = indptr[u_outside + 1] - indptr[u_outside]
        for d_val in np.unique(degs_out).tolist():
            d_int = int(d_val)
            if d_int <= 0:
                continue
            u_grp = u_outside[degs_out == d_int]
            starts_g = indptr[u_grp][:, None] + np.arange(d_int, dtype=np.int32)[None, :]
            v_mat = indices[starts_g]
            raw_br_mat = branches[starts_g]
            br_mat = raw_br_mat.astype(np.uint32, copy=False)
            edge_in_aff = aff_cam_lut[cam_ids[u_grp]][:, None] | aff_cam_lut[cam_ids[v_mat]]
            tc_mat = np.where(edge_in_aff, corr_time_costs_f32[starts_g], orig_time_costs[starts_g])
            u_rep = np.repeat(u_grp, d_int)
            v_flat = v_mat.ravel()
            dots_mat = np.sum(emb[u_rep] * emb[v_flat], axis=1).reshape(len(u_grp), d_int)
            vis_mat = np.clip(1.0 - dots_mat, 0.0, 2.0)
            new_c_mat = (alpha * vis_mat + (1.0 - alpha) * tc_mat).astype(np.float32)

            if isolated_set or bad_by_u:
                invalid_sentinel = np.float32(np.inf)
                if isolated_set:
                    bad_uv = iso_lut[u_grp][:, None] | iso_lut[v_mat]
                    new_c_mat = np.where(bad_uv, invalid_sentinel, new_c_mat)
                if bad_by_u:
                    hit_rows = np.flatnonzero(bad_u_lut[u_grp])
                    for r_i in hit_rows.tolist():
                        b_vs = bad_by_u[int(u_grp[r_i])]
                        for c_i, v_val in enumerate(v_mat[r_i].tolist()):
                            if int(v_val) in b_vs:
                                new_c_mat[r_i, c_i] = invalid_sentinel

            m = min(d_int, k_fb)
            if d_int > k_fb:
                part_idx = np.argpartition(new_c_mat, k_fb - 1, axis=1)[:, :k_fb]
                part_c = np.take_along_axis(new_c_mat, part_idx, axis=1)
                sub_ord = np.argsort(part_c, axis=1)
                top_idx = np.take_along_axis(part_idx, sub_ord, axis=1)
            else:
                top_idx = np.argsort(new_c_mat, axis=1)

            chosen_v = np.take_along_axis(v_mat, top_idx, axis=1)
            chosen_c = np.take_along_axis(new_c_mat, top_idx, axis=1)
            chosen_b = np.take_along_axis(br_mat, top_idx, axis=1)
            infeasible_slots = (~np.isfinite(chosen_c)) | (chosen_c >= dc_eff)
            if np.any(infeasible_slots):
                chosen_v = np.where(infeasible_slots, -1, chosen_v).astype(np.int32)
                chosen_c = np.where(infeasible_slots, dummy_cost, chosen_c).astype(np.float32)
                chosen_b = np.where(infeasible_slots, 0, chosen_b).astype(np.uint32)

            if m < k_fb:
                fb_targets[u_grp, m:] = -1
                fb_costs_f32[u_grp, m:] = dummy_cost
                fb_corridors[u_grp, m:] = 0
            fb_targets[u_grp, :m] = chosen_v
            fb_costs_f32[u_grp, :m] = chosen_c
            fb_corridors[u_grp, :m] = chosen_b

    sub_t = fb_targets[affected_u]
    sub_c = fb_costs_f32[affected_u]
    sub_b = fb_corridors[affected_u]
    inv_sub = (sub_t >= 0) & (sub_c >= dc_eff)
    if isolated_set or bad_by_u:
        if isolated_set:
            inv_sub |= (iso_lut[affected_u][:, None] | iso_lut[np.maximum(0, sub_t)]) & (sub_t >= 0)
        if bad_by_u:
            hit_r2 = np.flatnonzero(bad_u_lut[affected_u])
            for r_idx in hit_r2.tolist():
                b_vs2 = bad_by_u[int(affected_u[r_idx])]
                for c_idx in range(k_fb):
                    v_val = int(sub_t[r_idx, c_idx])
                    if v_val >= 0 and v_val in b_vs2:
                        inv_sub[r_idx, c_idx] = True
    if np.any(inv_sub):
        sub_t = np.where(inv_sub, -1, sub_t).astype(np.int32)
        sub_c = np.where(inv_sub, dummy_cost, sub_c).astype(np.float32)
        sub_b = np.where(inv_sub, 0, sub_b).astype(np.uint32)
        need_rev_rebuild = True

    sort_key = np.where(sub_t >= 0, sub_c, np.inf)
    ord_2d = np.argsort(sort_key, axis=1)
    sorted_t = np.take_along_axis(sub_t, ord_2d, axis=1)
    raw_sorted_c = np.take_along_axis(sub_c, ord_2d, axis=1)
    valid_sorted = (sorted_t >= 0) & (raw_sorted_c < dc_eff)
    sorted_t = np.where(valid_sorted, sorted_t, -1).astype(np.int32)
    sorted_c_f16 = np.where(
        valid_sorted, np.minimum(raw_sorted_c, 65500.0).astype(np.float16), dummy_f16
    )
    sorted_c = sorted_c_f16.astype(np.float32)
    sorted_b = np.where(valid_sorted, np.take_along_axis(sub_b, ord_2d, axis=1), 0).astype(np.uint32)

    fb_targets[affected_u] = sorted_t
    fb_costs_out = fsi.fb_costs.copy()
    fb_costs_out[affected_u] = sorted_c_f16
    fb_corridors[affected_u] = sorted_b

    old_sub_t = fsi.fb_targets[affected_u]
    old_sub_c = old_fb_costs_aff
    old_match_c = fsi.match_cost[affected_u]
    curr_vs = fsi.succ_match[affected_u]
    has_m = curr_vs >= 0

    old_best_alt = np.min(
        np.where((old_sub_t >= 0) & (old_sub_t != curr_vs[:, None]), old_sub_c, np.inf),
        axis=1,
    )
    new_best_alt = np.min(
        np.where((sorted_t >= 0) & (sorted_t != curr_vs[:, None]), sorted_c, np.inf),
        axis=1,
    )

    m_mask = (sorted_t == curr_vs[:, None]) & has_m[:, None]
    found_in_topk = np.any(m_mask, axis=1)
    slot_pos = np.argmax(m_mask, axis=1)
    new_curr_c = np.where(
        found_in_topk,
        sorted_c[np.arange(len(affected_u)), slot_pos],
        dummy_cost,
    ).astype(np.float32)

    missing_matched = np.flatnonzero(has_m & (~found_in_topk))
    if len(missing_matched) > 0:
        emb = workload.embeddings
        for idx_m in missing_matched.tolist():
            u_m = int(affected_u[idx_m])
            v_m = int(curr_vs[idx_m])
            s, e = int(indptr[u_m]), int(indptr[u_m + 1])
            pos = np.flatnonzero(indices[s:e] == v_m)
            if len(pos) > 0:
                vis_m = float(np.clip(1.0 - np.sum(emb[u_m] * emb[v_m]), 0.0, 2.0))
                edge_m_aff = (int(cam_ids[u_m]) in aff_cam_set) or (int(cam_ids[v_m]) in aff_cam_set)
                tc_m = (
                    float(corr_time_costs_f32[s + int(pos[0])])
                    if edge_m_aff
                    else float(orig_time_costs[s + int(pos[0])])
                )
                new_curr_c[idx_m] = np.float32(
                    np.float16(min(alpha * vis_m + (1.0 - alpha) * tc_m, 65500.0))
                )

    updated_match_cost[affected_u] = np.where(
        has_m, np.minimum(dummy_cost, new_curr_c), dummy_cost
    ).astype(np.float32)

    curr_worsened = (new_curr_c >= dummy_cost) | (
        (new_curr_c > old_match_c + 1e-4) & (new_best_alt < new_curr_c - 1e-4)
    )
    alt_undercut = (new_best_alt < new_curr_c - 1e-4) & (new_best_alt < old_best_alt - 1e-4)
    reeval_mask = has_m & (curr_worsened | alt_undercut)
    reeval_u_arr = affected_u[reeval_mask]
    reeval_v_arr = curr_vs[reeval_mask]
    reeval_c_arr = new_curr_c[reeval_mask]

    reeval_edges: Set[Tuple[int, int]] = {
        (int(u_r), int(v_r)) for u_r, v_r in zip(reeval_u_arr.tolist(), reeval_v_arr.tolist())
    }
    reeval_raw_costs: Dict[Tuple[int, int], float] = {
        (int(u_r), int(v_r)): float(c_r)
        for u_r, v_r, c_r in zip(reeval_u_arr.tolist(), reeval_v_arr.tolist(), reeval_c_arr.tolist())
    }

    cand_valid = (sorted_t >= 0) & (sorted_c < dummy_cost - 1e-4)
    own_improved = np.any(
        cand_valid & ((sorted_t != old_sub_t) | (sorted_c < old_sub_c - 1e-4)),
        axis=1,
    )
    occ_perturbed_lut = iso_lut | bad_u_lut
    if len(reeval_u_arr) > 0:
        occ_perturbed_lut = occ_perturbed_lut.copy()
        occ_perturbed_lut[reeval_u_arr] = True
    pred_of_t = np.where(sorted_t >= 0, fsi.pred_match[np.maximum(0, sorted_t)], 0)
    base0_changed = (sorted_c[:, :1] > old_sub_c[:, :1] + 1e-4) | own_improved[:, None]
    target_opened = np.any(
        cand_valid & (((pred_of_t < 0) & base0_changed) | occ_perturbed_lut[np.maximum(0, pred_of_t)]),
        axis=1,
    )
    viable_mask = (~has_m) & (sorted_t[:, 0] >= 0) & (sorted_c[:, 0] < dummy_cost - 1e-4) & (
        own_improved | target_opened
    )
    viable_sources: Set[int] = {int(u_v) for u_v in affected_u[viable_mask].tolist()}

    if need_rev_rebuild or np.any(fb_costs_out[affected_u] != fsi.fb_costs[affected_u]):
        rev_indptr, rev_sources, rev_costs, rev_corridors = _build_reverse_fsi_csr(
            num_nodes=fsi.num_nodes,
            fb_targets=fb_targets,
            fb_costs=fb_costs_out,
            fb_corridors=fb_corridors,
        )
    else:
        rev_indptr = fsi.rev_indptr
        rev_sources = fsi.rev_sources
        rev_costs = fsi.rev_costs
        rev_corridors = fsi.rev_corridors

    updated_fsi = FallbackSlackIndex(
        num_nodes=fsi.num_nodes,
        k_fb=fsi.k_fb,
        dummy_cost=fsi.dummy_cost,
        succ_match=fsi.succ_match,
        pred_match=fsi.pred_match,
        match_cost=updated_match_cost,
        fb_targets=fb_targets,
        fb_costs=fb_costs_out,
        fb_corridors=fb_corridors,
        rev_indptr=rev_indptr,
        rev_sources=rev_sources,
        rev_costs=rev_costs,
        rev_corridors=rev_corridors,
        base_build_time_ms=fsi.base_build_time_ms,
        fsi_extra_time_ms=fsi.fsi_extra_time_ms,
        fsi_build_overhead_pct=fsi.fsi_build_overhead_pct,
        base_memory_bytes=fsi.base_memory_bytes,
        fsi_extra_memory_bytes=fsi.fsi_extra_memory_bytes,
        fsi_memory_overhead_pct=fsi.fsi_memory_overhead_pct,
    )
    res = run_bounded_ivm(
        fsi=updated_fsi,
        certified_bad_edges=bad_edges_set,
        certified_bad_nodes=isolated_set if isolated_set else certified_bad_nodes,
        h_max=h_max,
        delta_max=delta_max,
        re_evaluate_edges=reeval_edges,
        re_evaluate_raw_costs=reeval_raw_costs,
        newly_viable_sources=viable_sources,
    )
    t1 = time.perf_counter()
    res.total_latency_ms = float((t1 - t0) * 1000.0)
    res.per_update_latency_ms = res.total_latency_ms / max(1, len(affected_u))
    return res
