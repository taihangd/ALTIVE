# ALTIVE: Cascade-Aware Trajectory View Maintenance with Fallback Slack Indexing

Reference implementation of **ALTIVE** and the **Fallback Slack Index (FSI)** for the paper *"ALTIVE: Cascade-Aware Trajectory View Maintenance with Fallback Slack Indexing"*.

## Repository Structure

```text
.
├── main.py                      # Main trajectory view materialization, verification, IVM & refresh CLI pipeline
├── load_data.py                 # Sighting stream, candidate CSR graph, verifier, and optional GT loader
├── eval.py                      # Disjoint trajectory chain extraction, optional IDF1/CRR accuracy, and latency/memory telemetry
├── altive/
│   ├── __init__.py              # Clean public exports
│   ├── fsi_index.py             # Stage 1: Fallback Slack Index (FSI), base matching, and prefix retirement
│   ├── hub_verification.py      # Stage 2: Cross-Corridor Entropy (CCE), cascade reach, and CELF hub selection
│   ├── bounded_ivm.py           # Stage 3: Bounded Alternating IVM and localized corridor FSI refresh
│   ├── transit_refresh.py       # Stage 4: Two-pass anchor-guided corridor transit-residual refresh
│   └── pipeline.py              # End-to-end AltiveEngine orchestrator
└── configs/
    └── default_config.yaml      # FSI, hub verification, bounded IVM, and transit refresh hyperparameters
```

## Quick Start

1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

2. Run the self-contained synthetic corridor demo out of the box:
   ```bash
   python3 main.py --cfg_file configs/default_config.yaml --demo
   ```

3. Or run end-to-end trajectory materialization and incremental maintenance on a `.npz` stream archive:
   ```bash
   python3 main.py --cfg_file configs/default_config.yaml --input_npz data/stream.npz --output_npz outputs/repaired.npz
   ```

4. Or invoke `AltiveEngine` from Python:
   ```python
   from altive import AltiveEngine
   from load_data import load_stream

   workload = load_stream("data/stream.npz")
   engine = AltiveEngine.from_yaml("configs/default_config.yaml")
   result = engine.run(workload, verifier_fn=verifier_fn)
   ```
