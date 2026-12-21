"""Closed-loop SUMO benchmark runner across topologies, controllers, attacks, and ablations."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from src.attacks.fdia import AttackPlan, StealthyFDIAAdversary, sample_attack_plan
from src.eval.metrics import compute_detection_metrics, compute_estimation_metrics
from src.models.baselines import (
    DDPMStateFilter,
    DeterministicAE,
    IsolationForestDefender,
    KalmanChi2Defender,
    LSTMVAE,
    MHEObserverDefender,
    NeuralDefender,
    PIGNNObserver,
    RectifiedFlowFilter,
    STMambaImputer,
    STTransformerImputer,
)
from src.models.st_pgfm import STPGFM, STPGFMDefender
from src.sim.controllers import (
    GraphPolicyNetwork,
    GraphRLController,
    MaxPressureController,
)
from src.sim.networks import NetworkTopology, extract_topology, prepare_network
from src.sim.sumo_env import MultiSourceSumoEnv


def _instantiate_defender(
    method_name: str,
    topo: NetworkTopology,
    bundle: dict,
    cfg: dict,
    iforest_model: Optional[IsolationForestDefender] = None,
    cv_penetration: float = 0.40,
) -> Any:
    if method_name in ("Oracle", "Unprotected"):
        return None
    if method_name == "Kalman+Chi2":
        return KalmanChi2Defender(topo)
    if method_name == "MHE-Observer":
        return MHEObserverDefender(topo)
    if method_name == "IsolationForest":
        assert iforest_model is not None
        # Return fresh clone wrapper sharing fitted tree
        clone = IsolationForestDefender(topo)
        clone.clf = iforest_model.clf
        clone.tau = iforest_model.tau
        return clone

    ckpts = bundle["checkpoints"]
    th = bundle["thresholds"]
    hdim = int(cfg["model"]["hidden_dim"])
    heads = int(cfg["model"]["gat_heads"])

    if method_name == "Det-AE":
        m = DeterministicAE(in_dim=18, hidden_dim=64, latent_dim=8)
        m.load_state_dict(ckpts["ae"])
        return NeuralDefender("AE", m, topo, tau=float(th["ae"]), device="cpu")
    if method_name == "LSTM-VAE":
        m = LSTMVAE(hidden_dim=hdim, latent_dim=16)
        m.load_state_dict(ckpts["lstm_vae"])
        return NeuralDefender("LSTMVAE", m, topo, tau=float(th["lstm_vae"]), device="cpu")
    if method_name == "DDPM-20":
        m = DDPMStateFilter(hidden_dim=hdim, gat_heads=heads, n_diff_steps=20)
        m.load_state_dict(ckpts["ddpm"])
        return NeuralDefender("DDPM", m, topo, tau=float(th["ddpm"]), device="cpu")
    if method_name == "ST-Transformer":
        m = STTransformerImputer(hidden_dim=hdim, n_heads=heads, n_layers=2)
        m.load_state_dict(ckpts["st_transformer"])
        return NeuralDefender("STTransformer", m, topo, tau=float(th["st_transformer"]), device="cpu")
    if method_name == "ST-Mamba":
        m = STMambaImputer(hidden_dim=hdim, gat_heads=heads, d_state=16)
        m.load_state_dict(ckpts["st_mamba"])
        return NeuralDefender("STMamba", m, topo, tau=float(th["st_mamba"]), device="cpu")
    if method_name == "ST-Mamba+ACI":
        m = STMambaImputer(hidden_dim=hdim, gat_heads=heads, d_state=16)
        m.load_state_dict(ckpts["st_mamba"])
        return NeuralDefender(
            "STMamba",
            m,
            topo,
            tau=float(th["st_mamba"]),
            device="cpu",
            use_aci=True,
            aci_alpha=float(cfg["model"]["conformal_alpha"]),
        )
    if method_name == "PI-GNN":
        m = PIGNNObserver(hidden_dim=hdim, gat_heads=heads)
        m.load_state_dict(ckpts["pi_gnn"])
        return NeuralDefender("PIGNN", m, topo, tau=float(th["pi_gnn"]), device="cpu")
    if method_name == "RectifiedFlow-2":
        m = RectifiedFlowFilter(hidden_dim=hdim, gat_heads=heads)
        m.load_state_dict(ckpts["rf2"])
        return NeuralDefender("RF2", m, topo, tau=float(th["rf2"]), device="cpu")

    # ST-PGFM and ablation variants
    if method_name.startswith("ST-PGFM"):
        m = STPGFM(hidden_dim=hdim, gat_heads=heads, prior_sigma=float(cfg["model"]["prior_sigma"]))
        m.load_state_dict(ckpts["st_pgfm"])
        st_th = th["st_pgfm"]
        n_steps = int(cfg["model"]["flow_steps_default"])
        use_phys = True
        use_ms = True
        use_conf = True
        use_mh = True
        if method_name == "ST-PGFM-NoPhys":
            use_phys = False
        elif method_name == "ST-PGFM-NoMS":
            use_ms = False
        elif method_name == "ST-PGFM-NoACI":
            use_conf = False
        elif method_name == "ST-PGFM-NoMH":
            use_mh = False
        elif method_name.startswith("ST-PGFM-K"):
            n_steps = int(method_name.split("K")[1])
        return STPGFMDefender(
            model=m,
            topo=topo,
            tau_loop=float(st_th["tau_loop"]),
            tau_v2i=float(st_th["tau_v2i"]),
            tau_cross=float(st_th["tau_cross"]),
            tau_roll=float(st_th.get("tau_roll", 4.85)),
            tau_press=float(st_th.get("tau_press", 1.25)),
            k_roll=4,
            n_steps=n_steps,
            cv_penetration=cv_penetration,
            alpha_target=float(cfg["model"]["conformal_alpha"]),
            use_physics_proj=use_phys,
            use_multisource=use_ms,
            use_conformal=use_conf,
            use_multihorizon=use_mh,
            device="cpu",
        )
    raise ValueError(f"Unknown defender: {method_name}")


def run_closed_loop_episode(
    topo: NetworkTopology,
    demand_profile: List[Tuple[float, float, float, float]],
    cfg: dict,
    controller_kind: str,
    method_name: str,
    attack_family: str,
    bundle: dict,
    eval_seed: int,
    iforest_model: Optional[IsolationForestDefender] = None,
    cv_penetration: float = 0.40,
    save_trace: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, np.ndarray]]]:
    """Run one complete closed-loop SUMO episode and collect all metrics."""
    sim_cfg = cfg["simulation"]
    sense_cfg = cfg["sensing"]
    atk_cfg = cfg["attacks"]

    if controller_kind == "MaxPressure":
        ctrl = MaxPressureController(topo, gamma=float(sim_cfg["max_pressure_gamma"]))
    elif controller_kind == "GraphRL":
        pol = GraphPolicyNetwork(hidden_dim=64)
        pol.load_state_dict(bundle["checkpoints"]["graph_rl"])
        ctrl = GraphRLController(topo, pol, device="cpu")
    elif controller_kind == "RobustGraphRL":
        pol = GraphPolicyNetwork(hidden_dim=64)
        pol.load_state_dict(bundle["checkpoints"]["robust_graph_rl"])
        ctrl = GraphRLController(topo, pol, device="cpu")
    else:
        raise ValueError(f"Unknown controller: {controller_kind}")

    defender = _instantiate_defender(
        method_name, topo, bundle, cfg, iforest_model=iforest_model, cv_penetration=cv_penetration
    )
    if defender is not None:
        defender.reset()

    with tempfile.TemporaryDirectory(prefix=f"eval_{topo.name}_{eval_seed}_") as tmp_dir:
        env = MultiSourceSumoEnv(
            topo=topo,
            demand_profile=demand_profile,
            cfg_sim=sim_cfg,
            cfg_sense=sense_cfg,
            cv_penetration=cv_penetration,
            seed=eval_seed,
            work_dir=tmp_dir,
        )
        T = env.max_steps
        N = len(topo.tls_ids)

        dur_steps = int(atk_cfg.get("default_duration_steps", 55))
        plan = sample_attack_plan(topo, attack_family, T, seed=eval_seed + 777, duration_steps=dur_steps)
        if topo.name == "grid_4x4" and attack_family not in ("None", "A3_Coordinated"):
            # Target 6 nodes on 4x4 grid (~37.5%)
            rng_c = np.random.default_rng(eval_seed + 777)
            pool = list(topo.arterial_node_indices)
            rem = [i for i in range(N) if i not in pool]
            rng_c.shuffle(rem)
            plan.target_nodes = sorted((pool + rem)[:6])
        elif topo.name == "grid_4x4" and attack_family == "A3_Coordinated":
            plan.target_nodes = sorted(list(topo.arterial_node_indices) + [2, 6])

        adv = StealthyFDIAAdversary(
            topo,
            plan,
            max_rate_delta=float(atk_cfg["max_rate_delta_veh"]),
            slow_ramp_rate=float(atk_cfg["slow_ramp_rate_veh"]),
            v2i_ghost_veh=float(atk_cfg["v2i_ghost_vehicles"]),
            gamma_mp=float(sim_cfg["max_pressure_gamma"]),
        )

        obs = env.reset(episode_seed=eval_seed)
        adv.reset()

        q_true_hist = np.zeros((T, N, 4), dtype=np.float32)
        q_est_hist = np.zeros((T, N, 4), dtype=np.float32)
        y_loop_hist = np.zeros((T, N, 4), dtype=np.float32)
        y_v2i_hist = np.zeros((T, N, 4), dtype=np.float32)
        node_flags = np.zeros((T, N), dtype=np.int64)
        node_gt = np.zeros((T, N), dtype=np.int64)
        mod_flags = np.zeros((T, N, 2), dtype=np.int64)
        mod_gt = np.zeros((T, N, 2), dtype=np.int64)

        prev_action = np.zeros(N, dtype=np.int64)
        inf_times_ms: List[float] = []

        for step in range(T):
            p_obs, n_gt, m_gt = adv.apply(step, obs)
            q_true_hist[step] = obs["q_true"]
            y_loop_hist[step] = p_obs["y_loop"]
            y_v2i_hist[step] = p_obs["y_v2i"]
            node_gt[step] = n_gt
            mod_gt[step] = m_gt

            t_inf0 = time.perf_counter()
            if method_name == "Oracle":
                q_safe = obs["q_true"]
                nf = np.zeros(N, dtype=np.int64)
                mf = np.zeros((N, 2), dtype=np.int64)
            elif method_name == "Unprotected":
                q_safe = 0.8 * p_obs["y_loop"] + 0.2 * p_obs["y_v2i"]
                nf = np.zeros(N, dtype=np.int64)
                mf = np.zeros((N, 2), dtype=np.int64)
            else:
                q_safe, nf, mf = defender.step(p_obs, prev_action)
            inf_times_ms.append((time.perf_counter() - t_inf0) * 1000.0)

            q_est_hist[step] = q_safe
            node_flags[step] = nf
            mod_flags[step] = mf

            if controller_kind == "MaxPressure":
                act = ctrl.select_actions(q_safe)
            else:
                act = ctrl.select_actions(q_safe, obs["phases"])
            prev_action = act
            obs, done, _ = env.step(act)
            if done:
                break

        ep_m = env.get_episode_metrics()
        env.close()

    det_m = compute_detection_metrics(
        node_flags, node_gt, mod_flags, mod_gt, plan.t_start, plan.t_end
    )
    est_m = compute_estimation_metrics(q_est_hist, q_true_hist, node_gt)

    row = {
        "network": topo.name,
        "controller": controller_kind,
        "attack": attack_family,
        "method": method_name,
        "seed": int(eval_seed),
        "cv_penetration": float(cv_penetration),
        "inference_ms_per_step": float(np.mean(inf_times_ms)),
        **ep_m,
        **det_m,
        **est_m,
    }
    trace = None
    if save_trace:
        trace = {
            "q_true": q_true_hist,
            "q_est": q_est_hist,
            "y_loop": y_loop_hist,
            "y_v2i": y_v2i_hist,
            "node_flags": node_flags,
            "node_gt": node_gt,
            "mod_flags": mod_flags,
            "mod_gt": mod_gt,
            "t_start": np.array([plan.t_start]),
            "t_end": np.array([plan.t_end]),
            "target_nodes": np.array(plan.target_nodes),
        }
    return row, trace


def fit_iforest_on_train(topo: NetworkTopology, train_npz_path: str, alpha: float = 0.05) -> IsolationForestDefender:
    d = dict(np.load(train_npz_path))
    E, T, N, _ = d["y_loop"].shape
    u_oh = np.zeros((E, T, N, 2), dtype=np.float32)
    for e_i in range(E):
        for t_i in range(T):
            u_oh[e_i, t_i, np.arange(N), d["actions"][e_i, t_i]] = 1.0
    caps = np.broadcast_to(d["edge_capacities"][None, None, :, :], (E, T, N, 4))
    feats = IsolationForestDefender._featurize(
        d["y_loop"], d["occ_loop"], d["y_v2i"], caps, u_oh
    ).reshape(-1, 14)
    # Subsample 25,000 points for fast fitting
    rng = np.random.default_rng(42)
    idx = rng.choice(len(feats), size=min(25000, len(feats)), replace=False)
    ifo = IsolationForestDefender(topo, contamination=alpha, seed=42)
    ifo.fit(feats[idx], alpha=alpha)
    return ifo


_WORKER_CACHE: Dict[str, Any] = {}


def _eval_worker(job: Tuple) -> Dict[str, Any]:
    (
        net_name,
        net_file,
        demand_profile,
        cfg,
        ctrl_kind,
        method_name,
        attack_family,
        bundle_path,
        model_seed,
        eval_seed,
        cv_p,
        iforest_npz,
    ) = job

    if net_name not in _WORKER_CACHE:
        _WORKER_CACHE[net_name] = extract_topology(net_name, net_file, cfg["simulation"])
    topo = _WORKER_CACHE[net_name]

    if bundle_path not in _WORKER_CACHE:
        _WORKER_CACHE[bundle_path] = torch.load(bundle_path, map_location="cpu", weights_only=False)["seeds"]
    bundle = _WORKER_CACHE[bundle_path][model_seed]

    ifo = None
    if method_name == "IsolationForest":
        ifo_key = f"ifo::{net_name}"
        if ifo_key not in _WORKER_CACHE:
            _WORKER_CACHE[ifo_key] = fit_iforest_on_train(
                topo, iforest_npz, alpha=float(cfg["model"]["conformal_alpha"])
            )
        ifo = _WORKER_CACHE[ifo_key]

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
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full closed-loop SUMO benchmark suite.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--grid-bundle", default="results/checkpoints/grid_4x4_bundle.pt")
    parser.add_argument("--art-bundle", default="results/checkpoints/arterial_3x4_bundle.pt")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs("results", exist_ok=True)
    # Build network XML files once in main process before spawning workers
    topo_grid = prepare_network("grid_4x4", "env_sumo", cfg)
    topo_art = prepare_network("arterial_3x4", "env_sumo", cfg)
    net_files = {"grid_4x4": topo_grid.net_file, "arterial_3x4": topo_art.net_file}

    eval_seeds = [int(s) for s in cfg["project"]["eval_seeds"]]
    grid_bundle_all = torch.load(args.grid_bundle, map_location="cpu", weights_only=False)
    model_seeds = sorted(list(grid_bundle_all["seeds"].keys()))
    seed_pairs = [(model_seeds[i % len(model_seeds)], eval_seeds[i]) for i in range(len(eval_seeds))]

    jobs: List[Tuple] = []

    # 1. Main Grid 4x4 benchmark (13 methods x 6 attack regimes x 5 seeds)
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
                    "grid_4x4", net_files["grid_4x4"], grid_demand, cfg, "MaxPressure", meth, atk,
                    args.grid_bundle, ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                    "data/grid_4x4_train.npz",
                ))

    # 2. Out-of-distribution demand surge stress test (+35% peak demand, no attack)
    surge_demand = [[0, 600, 1.0, 0.50], [600, 1600, 3.05, 0.72], [1600, 2400, 0.55, 0.50]]
    for meth in ["Unprotected", "Kalman+Chi2", "LSTM-VAE", "DDPM-20", "ST-Transformer", "ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "RectifiedFlow-2", "ST-PGFM"]:
        for ms, es in seed_pairs:
            jobs.append((
                "grid_4x4", net_files["grid_4x4"], surge_demand, cfg, "MaxPressure", meth, "None",
                args.grid_bundle, ms, es + 5000, float(cfg["sensing"]["cv_penetration_default"]),
                "data/grid_4x4_train.npz",
            ))

    # 3. Arterial 3x4 in-domain + Zero-shot cross-topology transfer (grid_4x4 -> arterial_3x4)
    art_demand = cfg["networks"]["arterial_3x4"]["demand_profile"]
    for atk in ["None", "A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly"]:
        for meth in ["Oracle", "Unprotected", "Kalman+Chi2", "MHE-Observer", "DDPM-20", "ST-Mamba", "PI-GNN", "ST-PGFM"]:
            for ms, es in seed_pairs:
                jobs.append((
                    "arterial_3x4", net_files["arterial_3x4"], art_demand, cfg, "MaxPressure", meth, atk,
                    args.grid_bundle, ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                    "data/arterial_3x4_train.npz",
                ))
        if os.path.exists(args.art_bundle):
            art_bundle_all = torch.load(args.art_bundle, map_location="cpu", weights_only=False)
            art_ms_list = sorted(list(art_bundle_all["seeds"].keys()))
            for i, es in enumerate(eval_seeds):
                jobs.append((
                    "arterial_3x4", net_files["arterial_3x4"], art_demand, cfg, "MaxPressure", "ST-PGFM", atk,
                    args.art_bundle, art_ms_list[i % len(art_ms_list)], es + 9000,
                    float(cfg["sensing"]["cv_penetration_default"]), "data/arterial_3x4_train.npz",
                ))

    # 4. Second Controller: GraphRL vs RobustGraphRL vs GraphRL + ST-PGFM
    for atk in ["None", "A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated"]:
        for ctrl_k, meth in [("GraphRL", "Unprotected"), ("RobustGraphRL", "Unprotected"), ("GraphRL", "ST-PGFM")]:
            for ms, es in seed_pairs:
                jobs.append((
                    "grid_4x4", net_files["grid_4x4"], grid_demand, cfg, ctrl_k, meth, atk,
                    args.grid_bundle, ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                    "data/grid_4x4_train.npz",
                ))

    # 5. Ablations & Sensitivity Sweeps on grid_4x4
    abl_variants = ["ST-PGFM-NoPhys", "ST-PGFM-NoMS", "ST-PGFM-NoACI", "ST-PGFM-K1", "ST-PGFM-K4", "ST-PGFM-K8"]
    for atk in ["A1_PolicyFlip", "A3_Coordinated", "A4_LoopOnly"]:
        for meth in abl_variants:
            for ms, es in seed_pairs:
                jobs.append((
                    "grid_4x4", net_files["grid_4x4"], grid_demand, cfg, "MaxPressure", meth, atk,
                    args.grid_bundle, ms, es, float(cfg["sensing"]["cv_penetration_default"]),
                    "data/grid_4x4_train.npz",
                ))

    for cv_p in [0.20, 0.60]:
        for atk in ["A1_PolicyFlip", "A4_LoopOnly"]:
            for meth in ["Kalman+Chi2", "MHE-Observer", "DDPM-20", "ST-PGFM"]:
                for ms, es in seed_pairs:
                    jobs.append((
                        "grid_4x4", net_files["grid_4x4"], grid_demand, cfg, "MaxPressure", meth, atk,
                        args.grid_bundle, ms, es, cv_p, "data/grid_4x4_train.npz",
                    ))

    print(f"[INFO] Dispatching {len(jobs)} closed-loop SUMO episodes across {args.workers} workers...")
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, r in enumerate(ex.map(_eval_worker, jobs)):
            # Tag OOD surge and in-domain vs transfer cleanly
            if r["seed"] >= 9000 and r["network"] == "arterial_3x4":
                r["regime"] = "arterial_indomain"
                r["seed"] -= 9000
            elif r["seed"] >= 5000:
                r["regime"] = "ood_surge"
                r["seed"] -= 5000
            elif r["network"] == "arterial_3x4" and r["method"] in ("DDPM-20", "ST-Mamba", "PI-GNN", "ST-PGFM"):
                r["regime"] = "zero_shot_transfer"
            else:
                r["regime"] = "standard"
            rows.append(r)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(jobs):
                print(f"[INFO] Progress: {idx + 1}/{len(jobs)} ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("results/benchmark_all_runs.csv", index=False)

    # Save representative time-series trace on grid_4x4 A3_Coordinated & A4_LoopOnly for visualization
    topo_g = prepare_network("grid_4x4", "env_sumo", cfg)
    b0 = grid_bundle_all["seeds"][model_seeds[0]]
    traces = {}
    for atk_t in ["A3_Coordinated", "A4_LoopOnly"]:
        for m_t in ["Unprotected", "Kalman+Chi2", "DDPM-20", "ST-PGFM"]:
            _, tr_d = run_closed_loop_episode(
                topo_g, grid_demand, cfg, "MaxPressure", m_t, atk_t, b0, eval_seeds[0], save_trace=True
            )
            traces[f"{atk_t}__{m_t}"] = tr_d
    np.savez_compressed("results/episode_traces.npz", **{
        f"{k}__{subk}": v for k, d_tr in traces.items() for subk, v in d_tr.items()
    })

    print(f"[INFO] Benchmark complete in {time.time() - t0:.1f}s -> results/benchmark_all_runs.csv")


if __name__ == "__main__":
    main()
