# Dataset Card: Multi-Network Multi-Source SUMO Signal Control Benchmark

## Overview

This dataset supports reproducible research on cyber-resilient estimation and anomaly localization in networked urban traffic signal control. All trajectories are generated in closed loop using Eclipse SUMO `1.29.0` (`libsumo`, 1 s physics integration step, 10 s signal control interval, 3 s yellow clearance) with a non-stationary three-regime traffic demand profile (2400 s / 240 control steps per episode).

## Topologies

| Split Prefix | Network | Intersections | Incoming Approaches | Geometry and Speed Limits | Mean / p95 / Max Queue (veh) | Train Episodes | Cal Episodes |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| `grid_4x4` | Homogeneous 4x4 grid | 16 | 64 | 250 m blocks, 2 lanes/approach, 50 km/h (13.89 m/s) | 3.34 / 24.0 / 62.0 | 24 (92,160 node-steps) | 6 (23,040 node-steps) |
| `arterial_3x4` | Heterogeneous 3x4 arterial corridor | 12 | 48 | `[200, 180, 320, 220, 200]` x `[200, 200, 280, 200]` m; 3-lane 60 km/h arterial (`row=1`), 2-lane 40 km/h cross streets | 2.94 / 17.0 / 78.0 | 18 (51,840 node-steps) | 6 (17,280 node-steps) |

## Non-Stationary Demand Schedule

Each 2400 s episode transitions smoothly through three Poisson inflow regimes:
- `0 - 600 s`: light off-peak buildup (`lambda = 0.90 veh/s` on `grid_4x4`, `0.75 veh/s` on `arterial_3x4`, balanced turning/arterial split `0.50`).
- `600 - 1600 s`: peak rush-hour surge (`lambda = 2.25 veh/s` on `grid_4x4`, `1.85 veh/s` on `arterial_3x4`, arterial bias `0.68`/`0.72`).
- `1600 - 2400 s`: off-peak dissipation (`lambda = 0.45 veh/s` on `grid_4x4`, `0.40 veh/s` on `arterial_3x4`).

An out-of-distribution (OOD) peak-surge evaluation regime scales `grid_4x4` arrivals to `1.0 / 3.05 / 0.55 veh/s` (+35.6% peak intensity).

## Tensor Schema (`.npz` Splits)

Each `.npz` archive (`data/grid_4x4_train.npz`, `data/grid_4x4_cal.npz`, `data/arterial_3x4_train.npz`, `data/arterial_3x4_cal.npz`) stores synchronized episode tensors ordered along cardinal directions `[N, E, S, W]` for every signalized intersection `i in {0, ..., N-1}`:

| Key | Shape | Dtype | Description |
| --- | --- | --- | --- |
| `q_true` | `[E, T, N, 4]` | `float32` | Ground-truth halting queue counts per incoming approach (vehicles). |
| `occ_true` | `[E, T, N, 4]` | `float32` | True link density ratio (`nveh / capacity`), clipped to `[0, 1]`. |
| `y_loop` | `[E, T, N, 4]` | `float32` | Noisy roadside loop/camera queue observation (`std = 0.50` veh). |
| `occ_loop` | `[E, T, N, 4]` | `float32` | Noisy roadside occupancy observation (`std = 0.02`). |
| `y_v2i` | `[E, T, N, 4]` | `float32` | Connected-vehicle (V2I) queue estimate scaled from binomial CV samples (`p_cv = 0.40` default). |
| `speed_v2i` | `[E, T, N, 4]` | `float32` | Normalized mean V2I probe speed on approach. |
| `actions` | `[E, T, N]` | `int64` | Binary Max-Pressure signal phase decision (`0`: N-S green, `1`: E-W green). |
| `adj` | `[N, N]` | `float32` | Directed upstream adjacency matrix (`adj[dst, src] = 1` when `src` discharges into `dst`). |
| `edge_capacities` | `[N, 4]` | `float32` | Physical vehicle storage capacities assuming 7.5 m effective vehicle headway. |
| `edge_lanes` | `[N, 4]` | `float32` | Number of lanes per incoming approach. |

## Closed-Loop Benchmark Output (`results/benchmark_all_runs.csv`)

The 1,070-episode evaluation log reports 25 schema fields per episode across 5 model/evaluation seeds (`seed` in `{101, 202, 303, 404, 505}`), 14 primary methods (`Oracle`, `Unprotected`, `Kalman+Chi2`, `MHE-Observer`, `IsolationForest`, `Det-AE`, `LSTM-VAE`, `DDPM-20`, `ST-Transformer`, `ST-Mamba`, `ST-Mamba+ACI`, `PI-GNN`, `RectifiedFlow-2`, and `ST-PGFM`, i.e., `ST-PGFM` alongside `Oracle`, `Unprotected`, and 11 active detection/estimation baselines) plus 7 `ST-PGFM` ablations/step variants, 6 threat scenarios (`None`, `A1_PolicyFlip`, `A2_SlowRamp`, `A3_Coordinated`, `A4_LoopOnly`, `A4_V2IOnly`), 2 controllers (`MaxPressure`, `GraphRL` / `RobustGraphRL` plus `GraphRL + ST-Mamba`), 2 topologies (including symmetric in-domain `ST-Mamba`, `ST-Mamba+ACI`, and `PI-GNN` on `arterial_3x4`), OOD demand surge, and V2I penetration rates (`0.20`, `0.40`, `0.60`), recording:
- **Traffic & Sustainability**: `mean_queue_veh`, `p95_queue_veh`, `avg_travel_time_s`, `avg_waiting_time_s`, `throughput_veh`, `departed_veh`, `spillback_events`, `co2_kg`, `fuel_l`.
- **Detection & Localization**: `node_tpr`, `node_fpr`, `node_f1`, `mod_loc_f1`, `det_delay_steps`.
- **State Recovery & Compute**: `rmse_all`, `mae_all`, `rmse_attacked`, `mae_attacked`, `inference_ms_per_step`.

## Data & Benchmark License

Generated synthetic benchmark splits and summary tables are distributed under CC-BY-4.0 / MIT alongside the simulation codebase. No personally identifiable or real-world proprietary detector data is included.
