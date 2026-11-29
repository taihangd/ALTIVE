"""
End-to-End ALTIVE Trajectory View Materialization and Maintenance Engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Set, Tuple
import numpy as np

from .bounded_ivm import IVMRepairResult, run_bounded_ivm
from .fsi_index import (
    AltiveConfig,
    FallbackSlackIndex,
    StreamRetirementResult,
    TrajectoryWorkload,
    build_fsi,
    retire_stream_prefix,
)
from .hub_verification import (
    VerificationResult,
    run_hub_verification,
    unlabeled_high_confidence_fallback,
)
from .transit_refresh import TransitRefreshResult, run_two_pass_transit_refresh


@dataclass
class PipelineExecutionResult:
    """Outputs and stage telemetry for an end-to-end ALTIVE execution."""

    workload_name: str
    num_nodes: int
    verification_mode: str
    fsi: FallbackSlackIndex
    verification: VerificationResult
    ivm_repair: IVMRepairResult
    transit_refresh: TransitRefreshResult
    certified_bad_edges: Set[Tuple[int, int]]
    certified_bad_nodes: Set[int]
    retirement: Optional[StreamRetirementResult] = None


class AltiveEngine:
    """
    End-to-end ALTIVE engine integrating:
      1. Stage 1 (`materialize`): Base one-to-one trajectory matching and Fallback Slack Index (FSI)
      2. Stage 2--3 (`verify_and_repair`): Budgeted hub verification and Bounded Alternating IVM
      3. Stage 4 (`refresh_transit`): Two-pass anchor-guided corridor transit-residual refresh
      4. Streaming (`retire_prefix`): Bounded-memory prefix retirement into archival int32 slots
    """

    def __init__(self, config: Optional[AltiveConfig] = None, **kwargs: object) -> None:
        if config is not None and kwargs:
            raise ValueError("Pass either `config` or keyword hyperparameters, not both.")
        self.config = config if config is not None else AltiveConfig(**kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_yaml(cls, config_path: str) -> "AltiveEngine":
        """Instantiate `AltiveEngine` from a YAML configuration file."""
        return cls(config=AltiveConfig.from_yaml(config_path))

    def materialize(
        self,
        workload: TrajectoryWorkload,
    ) -> Tuple[FallbackSlackIndex, np.ndarray]:
        """Execute Stage 1 base trajectory matching and Fallback Slack Index construction."""
        return build_fsi(workload, config=self.config)

    def verify_and_repair(
        self,
        workload: TrajectoryWorkload,
        fsi: FallbackSlackIndex,
        verifier_fn: Optional[Callable[[int, int], Tuple[bool, bool, bool]]] = None,
        precertified_bad_edges: Optional[Set[Tuple[int, int]]] = None,
        precertified_bad_nodes: Optional[Set[int]] = None,
        work_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        allow_unlabeled_fallback: bool = True,
    ) -> Tuple[VerificationResult, IVMRepairResult, Set[Tuple[int, int]], Set[int]]:
        """Execute Stage 2 budgeted hub verification and Stage 3 Bounded Alternating IVM."""
        ver_res = run_hub_verification(
            workload=workload,
            fsi=fsi,
            verifier_fn=verifier_fn,
            config=self.config,
        )
        has_embedded_labels = (
            getattr(workload, "is_black_hole", None) is not None
            or getattr(workload, "gt_vid", None) is not None
        )
        if precertified_bad_edges is not None or precertified_bad_nodes is not None:
            bad_edges = set(precertified_bad_edges or set())
            bad_nodes = set(precertified_bad_nodes or set())
        elif verifier_fn is not None or has_embedded_labels:
            bad_edges = ver_res.certified_bad_edges
            bad_nodes = ver_res.certified_bad_nodes
        elif allow_unlabeled_fallback:
            bad_edges, bad_nodes = unlabeled_high_confidence_fallback(
                fsi,
                ver_res.selected_edges,
                ver_res.edge_scores,
                ver_res.hubness_scores,
                ver_res.cce_scores,
            )
        else:
            bad_edges, bad_nodes = set(), set()

        ivm_res = run_bounded_ivm(
            fsi=fsi,
            certified_bad_edges=bad_edges,
            certified_bad_nodes=bad_nodes,
            work_state=work_state,
            config=self.config,
        )
        return ver_res, ivm_res, bad_edges, bad_nodes

    def refresh_transit(
        self,
        workload: TrajectoryWorkload,
        fsi: FallbackSlackIndex,
        certified_bad_edges: Set[Tuple[int, int]],
        certified_bad_nodes: Set[int],
        stage3_result: Optional[IVMRepairResult] = None,
    ) -> TransitRefreshResult:
        """Execute Stage 4 two-pass anchor-guided corridor transit-residual refresh."""
        return run_two_pass_transit_refresh(
            workload=workload,
            fsi=fsi,
            certified_bad_edges=certified_bad_edges,
            certified_bad_nodes=certified_bad_nodes,
            config=self.config,
            stage3_result=stage3_result,
        )

    def retire_prefix(
        self,
        timestamps: np.ndarray,
        succ_match: np.ndarray,
        pred_match: np.ndarray,
        horizon_cutoff_ts: float,
    ) -> StreamRetirementResult:
        """Retire finalized sighting prefixes before `horizon_cutoff_ts` into archival slots."""
        return retire_stream_prefix(
            timestamps=timestamps,
            succ_match=succ_match,
            pred_match=pred_match,
            horizon_cutoff_ts=horizon_cutoff_ts,
        )

    def run(
        self,
        workload: TrajectoryWorkload,
        verifier_fn: Optional[Callable[[int, int], Tuple[bool, bool, bool]]] = None,
        precertified_bad_edges: Optional[Set[Tuple[int, int]]] = None,
        precertified_bad_nodes: Optional[Set[int]] = None,
        verification_mode: str = "custom",
        horizon_cutoff_ts: Optional[float] = None,
    ) -> PipelineExecutionResult:
        """Run Stages 1--4 end-to-end (plus optional prefix retirement)."""
        fsi, _ = self.materialize(workload)
        ver_res, ivm_res, bad_edges, bad_nodes = self.verify_and_repair(
            workload=workload,
            fsi=fsi,
            verifier_fn=verifier_fn,
            precertified_bad_edges=precertified_bad_edges,
            precertified_bad_nodes=precertified_bad_nodes,
        )
        cal_res = self.refresh_transit(
            workload, fsi, bad_edges, bad_nodes, stage3_result=ivm_res
        )
        retirement = (
            self.retire_prefix(
                workload.timestamps,
                cal_res.repaired_succ,
                cal_res.repaired_pred,
                horizon_cutoff_ts,
            )
            if horizon_cutoff_ts is not None
            else None
        )
        return PipelineExecutionResult(
            workload_name=workload.name,
            num_nodes=workload.num_nodes,
            verification_mode=verification_mode,
            fsi=fsi,
            verification=ver_res,
            ivm_repair=ivm_res,
            transit_refresh=cal_res,
            certified_bad_edges=bad_edges,
            certified_bad_nodes=bad_nodes,
            retirement=retirement,
        )
