"""Main CLI pipeline entrypoint for ALTIVE trajectory view materialization and maintenance."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional
import numpy as np
import yaml

from altive import AltiveEngine
from eval import evaluate_pipeline
from load_data import generate_demo_stream, load_ground_truth, load_stream, resolve_verifier


def _resolve_path(path_str: str, base_dir: str) -> str:
    if not path_str or os.path.isabs(path_str):
        return path_str
    if os.path.exists(path_str):
        return os.path.normpath(path_str)
    repo_root = os.path.dirname(base_dir) if os.path.basename(base_dir) == "configs" else base_dir
    for cand_root in (repo_root, base_dir):
        candidate = os.path.normpath(os.path.join(cand_root, path_str))
        if os.path.exists(candidate):
            return candidate
    return os.path.normpath(os.path.join(repo_root, path_str))


def run_pipeline(
    cfg_file: str,
    input_npz: Optional[str] = None,
    verifier_npz: Optional[str] = None,
    gt_npz: Optional[str] = None,
    output_npz: Optional[str] = None,
    horizon_cutoff_ts: Optional[float] = None,
    demo: bool = False,
) -> Dict[str, Any]:
    cfg_file = _resolve_path(cfg_file, os.path.dirname(os.path.abspath(__file__)))
    with open(cfg_file, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    if demo:
        workload, verifier_fn, gt_data = generate_demo_stream()
        engine = AltiveEngine.from_yaml(cfg_file)
        exec_result = engine.run(
            workload=workload,
            verifier_fn=verifier_fn,
            verification_mode="demo_pair_verifier",
            horizon_cutoff_ts=horizon_cutoff_ts,
        )
        gt_data = dict(gt_data)
        gt_data["clean_pred_succ"] = gt_data["gt_succ"].copy()
        gt_data["corrupted_pred_succ"] = exec_result.fsi.succ_match.copy()
        return evaluate_pipeline(exec_result, gt_data=gt_data)

    cfg_dir = os.path.dirname(os.path.abspath(cfg_file))
    ds_cfg = raw_cfg.get("dataset", {})

    stream_path = (
        input_npz
        if input_npz
        else _resolve_path(str(ds_cfg.get("stream_file", "")).strip(), cfg_dir)
    )
    if not stream_path:
        raise ValueError("An input stream archive must be provided via --input_npz or dataset.stream_file.")

    ver_path = (
        verifier_npz
        if verifier_npz is not None
        else _resolve_path(str(ds_cfg.get("verifier_file", "")).strip(), cfg_dir)
    )
    gt_path = (
        gt_npz
        if gt_npz is not None
        else _resolve_path(str(ds_cfg.get("gt_file", "")).strip(), cfg_dir)
    )

    workload = load_stream(stream_path)
    verifier_fn, pre_edges, pre_nodes, ver_mode = resolve_verifier(
        stream_npz_path=stream_path,
        embeddings=workload.embeddings,
        verifier_npz_path=ver_path,
    )

    engine = AltiveEngine.from_yaml(cfg_file)
    exec_result = engine.run(
        workload=workload,
        verifier_fn=verifier_fn,
        precertified_bad_edges=pre_edges,
        precertified_bad_nodes=pre_nodes,
        verification_mode=ver_mode,
        horizon_cutoff_ts=horizon_cutoff_ts,
    )

    if output_npz:
        out_dir = os.path.dirname(os.path.abspath(output_npz))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(
            output_npz,
            succ_match=exec_result.transit_refresh.repaired_succ,
            pred_match=exec_result.transit_refresh.repaired_pred,
            selected_edges=np.asarray(exec_result.verification.selected_edges, dtype=np.int32),
            certified_bad_nodes=np.asarray(sorted(exec_result.certified_bad_nodes), dtype=np.int32),
        )

    gt_data = load_ground_truth(gt_path) if gt_path else load_ground_truth(stream_path)
    return evaluate_pipeline(exec_result, gt_data=gt_data)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ALTIVE Trajectory View Materialization and Maintenance Pipeline"
    )
    parser.add_argument(
        "--cfg_file",
        "--config",
        dest="cfg_file",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--input_npz",
        "--input-npz",
        dest="input_npz",
        type=str,
        default=None,
        help="Path to sighting stream and candidate CSR archive (.npz)",
    )
    parser.add_argument(
        "--verifier_npz",
        "--verifier-npz",
        dest="verifier_npz",
        type=str,
        default=None,
        help="Optional path to external verifier scores/weights (.npz)",
    )
    parser.add_argument(
        "--gt_npz",
        "--gt-npz",
        dest="gt_npz",
        type=str,
        default=None,
        help="Optional path to ground-truth trajectory labels (.npz) for accuracy evaluation",
    )
    parser.add_argument(
        "--output_npz",
        "--output-npz",
        dest="output_npz",
        type=str,
        default=None,
        help="Optional path to save repaired trajectory matching (.npz)",
    )
    parser.add_argument(
        "--horizon_cutoff_ts",
        "--horizon-cutoff-ts",
        dest="horizon_cutoff_ts",
        type=float,
        default=None,
        help="Optional timestamp cutoff for streaming prefix retirement",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a self-contained synthetic signalized-corridor stream demo",
    )
    args = parser.parse_args()
    summary = run_pipeline(
        cfg_file=args.cfg_file,
        input_npz=args.input_npz,
        verifier_npz=args.verifier_npz,
        gt_npz=args.gt_npz,
        output_npz=args.output_npz,
        horizon_cutoff_ts=args.horizon_cutoff_ts,
        demo=args.demo,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
