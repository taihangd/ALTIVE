"""
ALTIVE: Cascade-Aware Trajectory View Maintenance with Fallback Slack Indexing.
"""

from .fsi_index import (
    AltiveConfig,
    FallbackSlackIndex,
    StreamRetirementResult,
    TrajectoryWorkload,
    build_fsi,
    compute_candidate_edge_costs,
    retire_stream_prefix,
)
from .hub_verification import (
    VerificationResult,
    compute_cce_and_hubness,
    estimate_cascade_footprints,
    run_hub_verification,
    unlabeled_high_confidence_fallback,
)
from .bounded_ivm import (
    IVMRepairResult,
    refresh_corridor_transit_fsi,
    run_bounded_ivm,
)
from .transit_refresh import (
    TransitRefreshResult,
    run_two_pass_transit_refresh,
)
from .pipeline import (
    AltiveEngine,
    PipelineExecutionResult,
)

__all__ = [
    "AltiveConfig",
    "AltiveEngine",
    "FallbackSlackIndex",
    "IVMRepairResult",
    "PipelineExecutionResult",
    "StreamRetirementResult",
    "TrajectoryWorkload",
    "TransitRefreshResult",
    "VerificationResult",
    "build_fsi",
    "compute_candidate_edge_costs",
    "compute_cce_and_hubness",
    "estimate_cascade_footprints",
    "refresh_corridor_transit_fsi",
    "retire_stream_prefix",
    "run_bounded_ivm",
    "run_hub_verification",
    "run_two_pass_transit_refresh",
    "unlabeled_high_confidence_fallback",
]
