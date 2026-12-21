"""Parallel Modal closed-loop SUMO evaluator.

Distributes the 1,010-episode SUMO evaluation suite across ephemeral Modal
workers using cached SUMO binaries, Volume-stored datasets, and per-seed
checkpoints, returning results CSV and representative episode traces directly.
"""

from __future__ import annotations

import io
import os
import time
import zlib
from typing import Any, Dict, List, Tuple

import modal
import pandas as pd
import yaml


app = modal.App("trc-stpgfm-eval")
vol = modal.Volume.from_name("trc-stpgfm-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("sumo", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0",
        "numpy>=1.26",
        "pandas>=2.2",
        "pyyaml>=6.0",
        "scikit-learn>=1.4",
        "eclipse-sumo==1.29.0",
        "traci==1.29.0",
        "sumolib==1.29.0",
        "libsumo==1.29.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("configs", remote_path="/root/project/configs")
)


@app.function(image=image, cpu=2.0, timeout=900, volumes={"/vol": vol})
def eval_job_chunk(chunk_jobs: List[Tuple]) -> List[Dict[str, Any]]:
    import sys

    sys.path.insert(0, "/root/project")
    import torch

    torch.set_num_threads(1)
    from src.eval.run_benchmark import fit_iforest_on_train, run_closed_loop_episode
    from src.sim.networks import prepare_network

    vol.reload()
    with open("/root/project/configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    topo_cache: Dict[str, Any] = {}
    bundle_cache: Dict[str, Any] = {}
    ifo_cache: Dict[str, Any] = {}

    rows: List[Dict[str, Any]] = []
    for (net_name, demand_profile, ctrl_kind, method_name, attack_family, bundle_net, model_seed, eval_seed, cv_p) in chunk_jobs:
        if net_name not in topo_cache:
            topo_cache[net_name] = prepare_network(net_name, "/tmp/env_sumo", cfg)
        topo = topo_cache[net_name]

        b_key = f"{bundle_net}_seed{model_seed}"
        if b_key not in bundle_cache:
            obj = torch.load(f"/vol/checkpoints/{b_key}.pt", map_location="cpu", weights_only=False)
            bundle_cache[b_key] = obj["bundle"]
        bundle = bundle_cache[b_key]

        ifo = None
        if method_name == "IsolationForest":
            if net_name not in ifo_cache:
                ifo_cache[net_name] = fit_iforest_on_train(
                    topo, f"/vol/data/{net_name}_train.npz", alpha=float(cfg["model"]["conformal_alpha"])
                )
            ifo = ifo_cache[net_name]

        row, _ = run_closed_loop_episode(
            topo,
            demand_profile,
            cfg,
            ctrl_kind,
            method_name,
            attack_family,
            bundle,
            eval_seed,
            iforest_model=ifo,
            cv_penetration=cv_p,
            save_trace=False,
        )
        # Apply regime tagging cleanly
        if row["seed"] >= 9000 and row["network"] == "arterial_3x4":
            row["regime"] = "arterial_indomain"
            row["seed"] -= 9000
        elif row["seed"] >= 5000:
            row["regime"] = "ood_surge"
            row["seed"] -= 5000
        elif row["network"] == "arterial_3x4" and row["method"] in ("DDPM-20", "ST-Mamba", "PI-GNN", "ST-PGFM"):
            row["regime"] = "zero_shot_transfer"
        else:
            row["regime"] = "standard"
        rows.append(row)

    return rows


@app.function(image=image, cpu=2.0, timeout=300, volumes={"/vol": vol})
def recalibrate_vol_checkpoints() -> Dict[str, dict]:
    """Recalibrate stored checkpoint conformal thresholds on /vol/data/*_cal.npz."""
    import sys

    sys.path.insert(0, "/root/project")
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from src.eval.recalibrate import calibrate_stpgfm_thresholds
    from src.models.st_pgfm import STPGFM

    vol.reload()
    with open("/root/project/configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    hdim = int(cfg["model"]["hidden_dim"])
    heads = int(cfg["model"]["gat_heads"])
    prior_sigma = float(cfg["model"]["prior_sigma"])
    updated: Dict[str, dict] = {}

    for net_name in ["grid_4x4", "arterial_3x4"]:
        cal_npz = dict(np.load(f"/vol/data/{net_name}_cal.npz"))
        for ms in [42, 101, 202, 303, 404]:
            ckpt_path = f"/vol/checkpoints/{net_name}_seed{ms}.pt"
            if not os.path.exists(ckpt_path):
                continue
            obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            b = obj["bundle"]
            m = STPGFM(hidden_dim=hdim, gat_heads=heads, prior_sigma=prior_sigma)
            m.load_state_dict(b["checkpoints"]["st_pgfm"])
            th = calibrate_stpgfm_thresholds(m, cal_npz, cfg, device="cpu")
            b["thresholds"]["st_pgfm"] = th
            torch.save(obj, ckpt_path)
            updated[f"{net_name}_seed{ms}"] = th
    vol.commit()
    return updated


@app.function(image=image, cpu=2.0, timeout=600, volumes={"/vol": vol})
def collect_traces_modal(model_seed: int = 42, eval_seed: int = 101) -> bytes:
    import sys

    sys.path.insert(0, "/root/project")
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from src.eval.run_benchmark import run_closed_loop_episode
    from src.sim.networks import prepare_network

    vol.reload()
    with open("/root/project/configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    topo_g = prepare_network("grid_4x4", "/tmp/env_sumo", cfg)
    b0 = torch.load(f"/vol/checkpoints/grid_4x4_seed{model_seed}.pt", map_location="cpu", weights_only=False)["bundle"]
    grid_demand = cfg["networks"]["grid_4x4"]["demand_profile"]

    flat: Dict[str, np.ndarray] = {}
    for atk_t in ["A3_Coordinated", "A4_LoopOnly"]:
        for m_t in ["Unprotected", "Kalman+Chi2", "DDPM-20", "ST-PGFM"]:
            _, tr_d = run_closed_loop_episode(
                topo_g, grid_demand, cfg, "MaxPressure", m_t, atk_t, b0, eval_seed, save_trace=True
            )
            for subk, v in tr_d.items():
                flat[f"{atk_t}__{m_t}__{subk}"] = v
    buf = io.BytesIO()
    np.savez_compressed(buf, **flat)
    return zlib.compress(buf.getvalue(), level=6)


@app.local_entrypoint()
def main(chunk_size: int = 20) -> None:
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eval_seeds = [int(s) for s in cfg["project"]["eval_seeds"]]
    model_seeds = [42, 101, 202, 303, 404]
    seed_pairs = [(model_seeds[i % len(model_seeds)], eval_seeds[i]) for i in range(len(eval_seeds))]

    jobs: List[Tuple] = []
    grid_demand = cfg["networks"]["grid_4x4"]["demand_profile"]
    main_methods = [
        "Oracle", "Unprotected", "Kalman+Chi2", "MHE-Observer", "IsolationForest",
        "Det-AE", "LSTM-VAE", "DDPM-20", "ST-Transformer",
        "ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "RectifiedFlow-2", "ST-PGFM",
    ]
    main_attacks = ["None", "A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly", "A4_V2IOnly"]
    for atk in main_attacks:
        for meth in main_methods:
            for ms, es in seed_pairs:
                jobs.append((
                    "grid_4x4", grid_demand, "MaxPressure", meth, atk,
                    "grid_4x4", ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                ))

    surge_demand = [[0, 600, 1.0, 0.50], [600, 1600, 3.05, 0.72], [1600, 2400, 0.55, 0.50]]
    for meth in ["Unprotected", "Kalman+Chi2", "LSTM-VAE", "DDPM-20", "ST-Transformer", "ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "RectifiedFlow-2", "ST-PGFM"]:
        for ms, es in seed_pairs:
            jobs.append((
                "grid_4x4", surge_demand, "MaxPressure", meth, "None",
                "grid_4x4", ms, es + 5000, float(cfg["sensing"]["cv_penetration_default"]),
            ))

    art_demand = cfg["networks"]["arterial_3x4"]["demand_profile"]
    for atk in ["None", "A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly"]:
        for meth in ["Oracle", "Unprotected", "Kalman+Chi2", "MHE-Observer", "DDPM-20", "ST-Mamba", "PI-GNN", "ST-PGFM"]:
            for ms, es in seed_pairs:
                jobs.append((
                    "arterial_3x4", art_demand, "MaxPressure", meth, atk,
                    "grid_4x4", ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                ))
        for meth in ["ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "ST-PGFM"]:
            for ms, es in seed_pairs:
                jobs.append((
                    "arterial_3x4", art_demand, "MaxPressure", meth, atk,
                    "arterial_3x4", ms, es + 9000, float(cfg["sensing"]["cv_penetration_default"]),
                ))

    for atk in ["None", "A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated"]:
        for ctrl_k, meth in [("GraphRL", "Unprotected"), ("RobustGraphRL", "Unprotected"), ("GraphRL", "ST-Mamba"), ("GraphRL", "ST-PGFM")]:
            for ms, es in seed_pairs:
                jobs.append((
                    "grid_4x4", grid_demand, ctrl_k, meth, atk,
                    "grid_4x4", ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                ))

    abl_variants = ["ST-PGFM-NoPhys", "ST-PGFM-NoMS", "ST-PGFM-NoACI", "ST-PGFM-NoMH", "ST-PGFM-K1", "ST-PGFM-K4", "ST-PGFM-K8"]
    for atk in ["A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly"]:
        for meth in abl_variants:
            for ms, es in seed_pairs:
                jobs.append((
                    "grid_4x4", grid_demand, "MaxPressure", meth, atk,
                    "grid_4x4", ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                ))

    for cv_p in [0.20, 0.60]:
        for atk in ["A1_PolicyFlip", "A4_LoopOnly"]:
            for meth in ["Kalman+Chi2", "MHE-Observer", "DDPM-20", "ST-PGFM"]:
                for ms, es in seed_pairs:
                    jobs.append((
                        "grid_4x4", grid_demand, "MaxPressure", meth, atk,
                        "grid_4x4", ms, es, cv_p,
                    ))

    t0 = time.time()
    chunks = [jobs[i : i + chunk_size] for i in range(0, len(jobs), chunk_size)]
    print(f"[LOCAL] Dispatching {len(jobs)} SUMO episodes in {len(chunks)} Modal parallel chunks...")
    all_rows: List[Dict[str, Any]] = []
    for chunk_res in eval_job_chunk.map(chunks):
        all_rows.extend(chunk_res)

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv("results/benchmark_all_runs.csv", index=False)

    comp_tr = collect_traces_modal.remote(model_seeds[0], eval_seeds[0])
    with open("results/episode_traces.npz", "wb") as f:
        f.write(zlib.decompress(comp_tr))

    print(f"[LOCAL] Completed {len(all_rows)} episodes on Modal in {time.time() - t0:.1f}s -> results/benchmark_all_runs.csv")
