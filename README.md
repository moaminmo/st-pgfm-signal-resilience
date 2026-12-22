# ST-PGFM: Physics-Guided Spatio-Temporal Conditional Flow Matching for Cyber-Resilient Multi-Source Networked Traffic Signal Control

> **Publication Status:** This repository provides the reference implementation, Eclipse SUMO 1.29.0 network generators, trained checkpoints, and closed-loop evaluation suite for a **submitted manuscript currently under peer review** at *Transportation Research Part C: Emerging Technologies* (not yet published). Bibliographic details and DOI links will be updated once the review process concludes.

**Authors**
- **Mohammad Amin Moradi** — School of Architecture and Engineering, University College of Rouzbahan, Mazandaran, Iran
- **Zahra Moradi**\* — Department of Geography and Urban Planning, Faculty of Humanities, Tarbiat Modares University, Tehran, Iran (`zahra_moradi@modares.ac.ir`)
- **Navid Niazkar** — Department of Mathematics and Industrial Engineering, Polytechnique Montréal, Montreal, Quebec, Canada

<p align="center">
  <img src="figures/Figure_1_Architecture.png" alt="ST-PGFM Architecture Overview" width="88%">
</p>

## Benchmark Highlights (`1,070` Closed-Loop SUMO 1.29.0 Episodes)

Evaluated across `5` random seeds on `grid_4x4` and `arterial_3x4` under clean traffic, four stealthy multi-source FDIA regimes (`A1`–`A4`), and a `+35.6%` out-of-distribution demand surge:

- **Attack-Free Calibration (`grid_4x4`)**: `FPR = 0.028`, `RMSE = 1.30`.
- **Detection & Modality Localization (`grid_4x4`)**:
  - `A1`: `Node F1 = 0.391`, `Modality F1 = 0.388`
  - `A2`: `Node F1 = 0.666`, `Modality F1 = 0.675`
  - `A3`: `Node F1 = 0.763`, `Modality F1 = 0.781` (mitigated state `RMSE = 5.36` vs. `9.86–14.72` for baselines)
  - `A4-Loop`: `Node F1 = 0.717`, `Modality F1 = 0.587`
  - `A4-V2I`: `Node F1 = 0.474`, `Modality F1 = 0.409`
- **OOD `+35.6%` Demand Surge Robustness**: `ST-PGFM` keeps false positives below the `0.05` conformal target (`FPR = 0.046`), outperforming `ST-Mamba+ACI` (`0.183`), `DDPM-20` (`0.193`), `LSTM-VAE` (`0.213`), `ST-Transformer` (`0.241`), `ST-Mamba` (`0.258`), `PI-GNN` (`0.258`), `RectifiedFlow-2` (`0.278`), and `Kalman+Chi2` (`0.352`).
- **Statistical Significance (`N = 25`, paired Wilcoxon vs. 12 competitors)**: `p <= 1.97e-6` (`Node F1`), `p <= 1.13e-6` (`Modality F1`), `p <= 2.56e-6` (`RMSE_attacked`).
- **Generalization Audit**: `val_to_train_ratio = 1.062` (`grid_4x4`) and `1.047` (`arterial_3x4`).

## Method Summary

Urban signal controllers increasingly fuse roadside loop/camera counts with connected-vehicle (V2I) probes. Because roadside units and wireless V2I channels exhibit independent failure and compromise modes, cyber defenses need to distinguish physical congestion surges from stealthy spoofing, isolate the corrupted sensing modality, and recover dynamically consistent queue states within each 10 s signal control step.

ST-PGFM addresses this closed-loop estimation and defense problem through four coupled components:

1. **Spatio-Temporal Graph Context Encoder**: A temporal GRU combined with two directed multi-head Graph Attention (`DirectedGATLayer`) blocks encodes local queue and occupancy histories (`W = 8` steps), previous signal phases (`u_{t-1}`), link geometries, and upstream neighbor discharges to form a dynamics-aligned prior `x_prior`.
2. **Optimal-Transport Conditional Flow Matching (OT-CFM)**: A time-conditioned residual velocity field integrates `x_prior` toward clean conditional queue distributions in `K = 2` Heun ODE steps, supporting inference-time data-consistency anchoring whenever one sensing stream remains uncompromised.
3. **Five-Stream Modality-Aware Adaptive Conformal Localization**: Split-conformal heteroscedastic nonconformity scores (`score_loop`, `score_v2i`, `score_cross`, a 4-step rollout consistency safeguard `score_roll`, and a signed cross-source pressure score `signed_press`) with Page CUSUM accumulation, Adaptive Conformal Inference, and Byzantine corroboration disambiguation separate Loop spoofing from V2I Sybil injections under non-stationary demand shifts.
4. **Macroscopic Flow-Conservation Polytope Projection**: Reconstructed queue vectors on flagged intersections are projected onto red-phase non-depletion, lane-scaled green discharge bounds, and approach capacity constraints before reaching Max-Pressure or Graph-RL signal controllers.

## Repository Structure

```text
configs/
  default.yaml                  # Simulation, sensing, model, and attack defaults
src/
  sim/
    networks.py                 # grid_4x4 and arterial_3x4 SUMO topology builders
    sumo_env.py                 # Closed-loop MultiSourceSumoEnv (libsumo/traci)
    controllers.py              # MaxPressureController and GraphRLController
    generate_dataset.py         # Multi-episode train/cal trajectory generator
  attacks/
    fdia.py                     # Rate-bounded A1, A2, A3, and A4 (Loop/V2I) attacks
  models/
    st_pgfm.py                  # STPGFM (245,928 params at H=96), STPGFMDefender, and polytope projection
    baselines.py                # Kalman+Chi2, MHE, IsolationForest, AE, LSTM-VAE, DDPM-20, ST-Transformer, ST-Mamba(+ACI), PI-GNN, RectifiedFlow-2
  eval/
    metrics.py                  # Node F1/FPR/TPR, modality localization F1, delay, queue RMSE
    recalibrate.py              # Five-stream Bonferroni split-conformal calibration helper
    run_benchmark.py            # Local closed-loop episode evaluation harness
    summarize_results.py        # Statistical aggregation, overfitting audit, and paired Wilcoxon tests
    plot_figures.py             # Vector PDF/EPS + 600 DPI PNG figure generator
  modal_jobs/
    train_pipeline.py           # Pure-PyTorch multi-seed training + best-val restoration + calibration pipeline
    run_modal.py                # Modal L4 GPU training launcher
    eval_modal.py               # Parallel Modal 1,070-episode SUMO benchmark runner
references/
  verified_references.json      # 55 metadata- and abstract-verified literature records
  verified_references.bib       # Matching BibTeX bibliography
tests/
  test_pipeline.py              # End-to-end topology, attack bound, and smoke tests
```

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verify installation and unit tests:

```bash
python -m pytest -v
```

### 2. Generate Multi-Network Benchmark Datasets

Generates clean training and calibration splits on `grid_4x4` (16 intersections) and `arterial_3x4` (12 heterogeneous intersections) under SUMO `1.29.0`:

```bash
python -m src.sim.generate_dataset --config configs/default.yaml --out-dir data
```

### 3. Training and Threshold Calibration

Multi-seed training (5 seeds across `ST-PGFM`, `DDPM-20`, `ST-Transformer`, `ST-Mamba`, `PI-GNN`, `RectifiedFlow-2`, `LSTM-VAE`, `Det-AE`, `GraphRL`, and `RobustGraphRL`) is configured for GPU execution via Modal (`L4`) or local PyTorch via `src/modal_jobs/train_pipeline.py`:

```bash
modal run src/modal_jobs/run_modal.py
```

### 4. Closed-Loop Evaluation, Statistical Summary, and Figures

Execute the 1,070-episode SUMO benchmark (or a single-episode smoke check via `src/eval/run_benchmark.py`), aggregate multi-seed tables/Wilcoxon tests, and regenerate figures:

```bash
modal run src/modal_jobs/eval_modal.py
python -m src.eval.summarize_results
python -m src.eval.plot_figures
```

Outputs are written to `results/benchmark_all_runs.csv`, `results/tables/*.csv`, `results/tables/significance_tests.json`, `results/tables/overfitting_audit.json`, and `figures/*.pdf` (plus `.eps` and 600 DPI `.png`).

## Repository Layout

- `configs/default.yaml`: Hyperparameters, network topologies, conformal settings, and SUMO scenario seeds.
- `src/attacks/fdia.py`: Stealthy multi-source FDIA regimes (`A1`–`A4`, single-source loop/V2I, and cross-source bias).
- `src/sim/`: Eclipse SUMO 1.29.0 network generators, multi-source telemetry extraction, and closed-loop signal controllers.
- `src/models/`: `ST-PGFM` implementation and neural/classical baselines (`ST-Mamba`, `ST-Mamba+ACI`, `DDPM-20`, `RectifiedFlow-2`, `PI-GNN`, `ST-Transformer`, `LSTM-VAE`, `Kalman+Chi2`).
- `src/eval/`: Closed-loop evaluator, adaptive conformal calibration, paired Wilcoxon significance suite, and figure generation.
- `src/modal_jobs/`: Distributed GPU training and parallel SUMO evaluation scripts for Modal.
- `data/`: Pre-generated SUMO network XML definitions and telemetry dataset splits (documented in `DATA_CARD.md`).
- `results/`: Pre-trained network bundles (`results/checkpoints/*.pt`), summary tables, and statistical audit outputs.
- `figures/`: Publication-ready figures (`.pdf`, `.eps`, and 600 DPI `.png`).
- `references/`: Verified reference metadata (`verified_references.json` and `verified_references.bib`).
- `tests/`: Unit and integration tests (`pytest -v`).

## License

Source code is released under the MIT License (see `LICENSE`). Benchmark telemetry splits and schemas are documented in `DATA_CARD.md`.

## Citation

The associated manuscript is **currently submitted and under peer review (unpublished)**. Until final publication and DOI assignment, please cite this repository and submitted work as:

```bibtex
@misc{moradi2026stpgfm,
  title        = {Physics-Guided Spatio-Temporal Conditional Flow Matching for Cyber-Resilient Multi-Source Networked Traffic Signal Control},
  author       = {Moradi, Mohammad Amin and Moradi, Zahra and Niazkar, Navid},
  year         = {2026},
  howpublished = {Manuscript submitted to Transportation Research Part C: Emerging Technologies (under review, unpublished)},
  url          = {https://github.com/moaminmo/st-pgfm-signal-resilience}
}
```
