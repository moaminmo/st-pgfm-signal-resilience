"""Unit and integration smoke tests for networks, attacks, models, and training."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch
import yaml

from src.attacks.fdia import StealthyFDIAAdversary, sample_attack_plan
from src.modal_jobs.train_pipeline import train_and_calibrate_bundle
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
from src.models.st_pgfm import STPGFM, STPGFMDefender, project_flow_conservation
from src.sim.controllers import GraphPolicyNetwork, GraphRLController, MaxPressureController
from src.sim.networks import prepare_network
from src.sim.sumo_env import MultiSourceSumoEnv


def _load_cfg() -> dict:
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_topologies_and_transfer_compatibility() -> None:
    cfg = _load_cfg()
    with tempfile.TemporaryDirectory() as tmp:
        g = prepare_network("grid_4x4", tmp, cfg)
        a = prepare_network("arterial_3x4", tmp, cfg)
        assert len(g.tls_ids) == 16
        assert len(a.tls_ids) == 12
        assert all(eid for row in g.in_edges for eid in row)
        assert all(eid for row in a.in_edges for eid in row)

        # Verify single STPGFM model runs across both N=16 and N=12 graphs
        model = STPGFM(hidden_dim=32, gat_heads=4)
        for topo in (g, a):
            n = len(topo.tls_ids)
            qh = torch.rand(2, 8, n, 4)
            oh = torch.rand(2, 8, n, 4)
            uh = torch.zeros(2, 8, n, 2)
            uh[..., 0] = 1.0
            geom = torch.rand(2, n, 8)
            adj = torch.tensor(topo.adj_matrix, dtype=torch.float32)
            qt = torch.rand(2, n, 4)
            ot = torch.rand(2, n, 4)
            st = torch.rand(2, n, 4)
            loss, _ = model.compute_training_loss(qh, oh, uh, geom, adj, qt, ot, st)
            assert torch.isfinite(loss)


def test_stealthy_attacks_obey_rate_bounds() -> None:
    cfg = _load_cfg()
    topo = prepare_network("arterial_3x4", "env_sumo", cfg)
    for fam in ["A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly", "A4_V2IOnly"]:
        plan = sample_attack_plan(topo, fam, max_steps=60, seed=7, duration_steps=20)
        adv = StealthyFDIAAdversary(topo, plan, max_rate_delta=3.0)
        adv.reset()
        prev_l = None
        for step in range(40):
            q = np.full((12, 4), 4.0, dtype=np.float32)
            obs = {
                "q_true": q,
                "y_loop": q.copy(),
                "occ_loop": q / topo.edge_capacities,
                "y_v2i": q.copy(),
                "speed_v2i": np.full((12, 4), 0.4, dtype=np.float32),
            }
            p_obs, n_mask, _ = adv.apply(step, obs)
            if prev_l is not None and fam != "A4_V2IOnly":
                max_jump = float(np.max(np.abs(p_obs["y_loop"] - prev_l)))
                assert max_jump <= 3.01, f"{fam} exceeded rate bound: {max_jump}"
            prev_l = p_obs["y_loop"].copy()
            if plan.t_start <= step < plan.t_end:
                assert n_mask.sum() == len(plan.target_nodes)


def test_one_epoch_training_and_defenders_smoke() -> None:
    cfg = _load_cfg()
    tr = dict(np.load("data/arterial_3x4_train.npz"))
    ca = dict(np.load("data/arterial_3x4_cal.npz"))
    # Slice 2 episodes for ultra-fast CPU dry run
    tr_s = {k: (v[:2] if v.ndim == 4 or (v.ndim == 3 and v.shape[0] > 12) else v) for k, v in tr.items()}
    ca_s = {k: (v[:2] if v.ndim == 4 or (v.ndim == 3 and v.shape[0] > 12) else v) for k, v in ca.items()}

    bundle = train_and_calibrate_bundle(
        tr_s, ca_s, cfg, seed=42, epochs_override=1, train_baselines=True, device_str="cpu"
    )
    assert "st_pgfm" in bundle["checkpoints"]
    assert "ddpm" in bundle["checkpoints"]
    assert "st_transformer" in bundle["checkpoints"]
    assert "st_mamba" in bundle["checkpoints"]
    assert "pi_gnn" in bundle["checkpoints"]
    assert "rf2" in bundle["checkpoints"]
    assert "lstm_vae" in bundle["checkpoints"]
    assert "ae" in bundle["checkpoints"]
    assert "graph_rl" in bundle["checkpoints"]

    topo = prepare_network("arterial_3x4", "env_sumo", cfg)
    model = STPGFM(hidden_dim=96, gat_heads=4)
    model.load_state_dict(bundle["checkpoints"]["st_pgfm"])
    th = bundle["thresholds"]["st_pgfm"]
    defender = STPGFMDefender(
        model, topo, th["tau_loop"], th["tau_v2i"], th["tau_cross"],
        tau_roll=th["tau_roll"], tau_press=th["tau_press"], device="cpu"
    )
    kalman = KalmanChi2Defender(topo)
    mhe = MHEObserverDefender(topo)
    mb_m = STMambaImputer(hidden_dim=96, gat_heads=4, d_state=16)
    mb_m.load_state_dict(bundle["checkpoints"]["st_mamba"])
    mb_def = NeuralDefender("STMamba", mb_m, topo, bundle["thresholds"]["st_mamba"], device="cpu", use_aci=True)
    pi_m = PIGNNObserver(hidden_dim=96, gat_heads=4)
    pi_m.load_state_dict(bundle["checkpoints"]["pi_gnn"])
    pi_def = NeuralDefender("PIGNN", pi_m, topo, bundle["thresholds"]["pi_gnn"], device="cpu")
    rf_m = RectifiedFlowFilter(hidden_dim=96, gat_heads=4)
    rf_m.load_state_dict(bundle["checkpoints"]["rf2"])
    rf_def = NeuralDefender("RF2", rf_m, topo, bundle["thresholds"]["rf2"], device="cpu")

    dummy_obs = {
        "y_loop": np.ones((12, 4), dtype=np.float32) * 3.0,
        "occ_loop": np.ones((12, 4), dtype=np.float32) * 0.1,
        "y_v2i": np.ones((12, 4), dtype=np.float32) * 3.2,
        "speed_v2i": np.ones((12, 4), dtype=np.float32) * 0.5,
    }
    prev_act = np.zeros(12, dtype=np.int64)
    for _ in range(10):
        q1, f1, m1 = defender.step(dummy_obs, prev_act)
        q2, f2, _ = kalman.step(dummy_obs, prev_act)
        q3, f3, _ = mhe.step(dummy_obs, prev_act)
        q4, _, _ = mb_def.step(dummy_obs, prev_act)
        q5, _, _ = pi_def.step(dummy_obs, prev_act)
        q6, _, _ = rf_def.step(dummy_obs, prev_act)
        assert q1.shape == (12, 4) and np.all(np.isfinite(q1))
        assert q2.shape == (12, 4) and q3.shape == (12, 4)
        assert np.all(np.isfinite(q4)) and np.all(np.isfinite(q5)) and np.all(np.isfinite(q6))
