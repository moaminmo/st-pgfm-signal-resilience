"""Parallel SUMO multi-network benchmark dataset generator.

Generates reproducible training, conformal calibration, and out-of-distribution
demand-surge splits across ``grid_4x4`` and ``arterial_3x4`` using libsumo.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import yaml

from src.sim.controllers import MaxPressureController
from src.sim.networks import NetworkTopology, prepare_network
from src.sim.sumo_env import MultiSourceSumoEnv


def _run_single_episode(args: Tuple) -> Dict[str, np.ndarray]:
    (
        net_name,
        net_file,
        demand_profile,
        cfg_sim,
        cfg_sense,
        seed,
        cv_penetration,
    ) = args
    from src.sim.networks import extract_topology

    art_row = 1
    topo = extract_topology(net_name, net_file, cfg_sim, arterial_row=art_row)
    ctrl = MaxPressureController(topo, gamma=float(cfg_sim["max_pressure_gamma"]))

    with tempfile.TemporaryDirectory(prefix=f"gen_{net_name}_{seed}_") as tmp_dir:
        env = MultiSourceSumoEnv(
            topo=topo,
            demand_profile=demand_profile,
            cfg_sim=cfg_sim,
            cfg_sense=cfg_sense,
            cv_penetration=cv_penetration,
            seed=seed,
            work_dir=tmp_dir,
        )
        obs = env.reset(episode_seed=seed)
        T = env.max_steps
        N = len(topo.tls_ids)

        q_true = np.zeros((T, N, 4), dtype=np.float32)
        occ_true = np.zeros((T, N, 4), dtype=np.float32)
        y_loop = np.zeros((T, N, 4), dtype=np.float32)
        occ_loop = np.zeros((T, N, 4), dtype=np.float32)
        y_v2i = np.zeros((T, N, 4), dtype=np.float32)
        speed_v2i = np.zeros((T, N, 4), dtype=np.float32)
        actions = np.zeros((T, N), dtype=np.int64)

        for step in range(T):
            q_true[step] = obs["q_true"]
            occ_true[step] = obs["occ_true"]
            y_loop[step] = obs["y_loop"]
            occ_loop[step] = obs["occ_loop"]
            y_v2i[step] = obs["y_v2i"]
            speed_v2i[step] = obs["speed_v2i"]

            # Clean oracle control during normal dataset collection
            act = ctrl.select_actions(obs["q_true"])
            actions[step] = act
            obs, done, _ = env.step(act)
            if done:
                break

        metrics = env.get_episode_metrics()
        env.close()

    return {
        "q_true": q_true,
        "occ_true": occ_true,
        "y_loop": y_loop,
        "occ_loop": occ_loop,
        "y_v2i": y_v2i,
        "speed_v2i": speed_v2i,
        "actions": actions,
        "metrics": metrics,
    }


def _collect_split(
    topo: NetworkTopology,
    demand_profile: List[Tuple[float, float, float, float]],
    cfg: dict,
    seeds: List[int],
    cv_penetration: float,
    workers: int,
) -> Dict[str, np.ndarray]:
    tasks = [
        (
            topo.name,
            topo.net_file,
            demand_profile,
            cfg["simulation"],
            cfg["sensing"],
            s,
            cv_penetration,
        )
        for s in seeds
    ]
    results: List[Dict[str, np.ndarray]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_run_single_episode, tasks):
            results.append(res)

    keys = ["q_true", "occ_true", "y_loop", "occ_loop", "y_v2i", "speed_v2i", "actions"]
    out = {k: np.stack([r[k] for r in results], axis=0) for k in keys}
    out["adj"] = topo.adj_matrix.astype(np.float32)
    out["edge_capacities"] = topo.edge_capacities.astype(np.float32)
    out["edge_lanes"] = topo.edge_lanes.astype(np.float32)
    out["edge_lengths_m"] = topo.edge_lengths_m.astype(np.float32)
    out["upstream_node"] = topo.upstream_node.astype(np.int64)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-network SUMO benchmark datasets.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env_dir = "env_sumo"
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    cv_p = float(cfg["sensing"]["cv_penetration_default"])

    summary: Dict[str, dict] = {}
    t0 = time.time()

    for net_name, n_train, n_cal, seed_base in [
        ("grid_4x4", 24, 6, 1000),
        ("arterial_3x4", 18, 6, 2000),
    ]:
        topo = prepare_network(net_name, env_dir, cfg)
        demand = cfg["networks"][net_name]["demand_profile"]

        train_seeds = [seed_base + i for i in range(n_train)]
        cal_seeds = [seed_base + 500 + i for i in range(n_cal)]

        print(f"[INFO] Collecting {net_name}: {n_train} train + {n_cal} cal episodes...")
        train_data = _collect_split(topo, demand, cfg, train_seeds, cv_p, args.workers)
        cal_data = _collect_split(topo, demand, cfg, cal_seeds, cv_p, args.workers)

        np.savez_compressed(os.path.join(data_dir, f"{net_name}_train.npz"), **train_data)
        np.savez_compressed(os.path.join(data_dir, f"{net_name}_cal.npz"), **cal_data)

        e_tr, T, N, _ = train_data["q_true"].shape
        summary[net_name] = {
            "nodes": int(N),
            "steps_per_ep": int(T),
            "train_episodes": int(e_tr),
            "train_transitions": int(e_tr * T * N),
            "cal_episodes": int(cal_data["q_true"].shape[0]),
            "mean_queue_train": float(train_data["q_true"].mean()),
            "p95_queue_train": float(np.percentile(train_data["q_true"], 95)),
            "max_queue_train": float(train_data["q_true"].max()),
        }

    with open(os.path.join(data_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[INFO] Completed all datasets in {time.time() - t0:.2f}s.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
