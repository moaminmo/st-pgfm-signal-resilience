"""Pure-PyTorch training and conformal calibration pipeline for ST-PGFM and baselines.

Designed to run identically on CPU (for fast local sanity tests) or on Modal
GPU (L4/A10G) for multi-seed full training, then return portable CPU state dicts
and validation calibration scores.
"""

from __future__ import annotations

import io
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.models.baselines import (
    DDPMStateFilter,
    DeterministicAE,
    LSTMVAE,
    PIGNNObserver,
    RectifiedFlowFilter,
    STMambaImputer,
    STTransformerImputer,
)
from src.models.st_pgfm import Q_SCALE, STPGFM
from src.sim.controllers import GraphPolicyNetwork


def build_window_tensors(
    npz_data: dict,
    win: int = 8,
    use_true_mix: bool = True,
) -> Dict[str, torch.Tensor]:
    """Convert episode arrays [E, T, N, ...] into sliding-window samples [M, ...].

    When `use_true_mix=False` (validation and conformal calibration splits),
    histories use strictly observable detector measurements (`y_loop`, `occ_loop`).
    """
    q = npz_data["q_true"]        # [E, T, N, 4]
    occ = npz_data["occ_true"]    # [E, T, N, 4]
    y_loop = npz_data["y_loop"]   # [E, T, N, 4]
    occ_loop = npz_data["occ_loop"]
    y_v2i = npz_data["y_v2i"]
    spd_v2i = npz_data["speed_v2i"]
    act = npz_data["actions"]     # [E, T, N]

    caps = npz_data["edge_capacities"]  # [N, 4]
    lanes = npz_data["edge_lanes"]      # [N, 4]
    adj = npz_data["adj"]               # [N, N]

    E, T, N, _ = q.shape
    u_oh = np.zeros((E, T, N, 2), dtype=np.float32)
    for e_i in range(E):
        for t_i in range(T):
            u_oh[e_i, t_i, np.arange(N), act[e_i, t_i]] = 1.0

    geom = np.concatenate([caps / 100.0, lanes / 3.0], axis=-1).astype(np.float32)  # [N, 8]

    q_hist_l, occ_hist_l, u_hist_l = [], [], []
    q_tgt_l, occ_tgt_l, spd_tgt_l = [], [], []
    yl_tgt_l, yv_tgt_l, ol_tgt_l, act_tgt_l = [], [], [], []

    for e_i in range(E):
        for t_i in range(win, T):
            if use_true_mix:
                q_hist_l.append(0.5 * q[e_i, t_i - win : t_i] + 0.5 * y_loop[e_i, t_i - win : t_i])
                occ_hist_l.append(0.5 * occ[e_i, t_i - win : t_i] + 0.5 * occ_loop[e_i, t_i - win : t_i])
            else:
                q_hist_l.append(y_loop[e_i, t_i - win : t_i])
                occ_hist_l.append(occ_loop[e_i, t_i - win : t_i])
            u_hist_l.append(u_oh[e_i, t_i - win : t_i])
            q_tgt_l.append(q[e_i, t_i])
            occ_tgt_l.append(occ[e_i, t_i])
            spd_tgt_l.append(spd_v2i[e_i, t_i])
            yl_tgt_l.append(y_loop[e_i, t_i])
            yv_tgt_l.append(y_v2i[e_i, t_i])
            ol_tgt_l.append(occ_loop[e_i, t_i])
            act_tgt_l.append(act[e_i, t_i])

    # Multi-step rollout windows (W + 4) for autoregressive prior consistency
    roll_q, roll_occ, roll_u = [], [], []
    roll_len = 4
    for e_i in range(E):
        for t_i in range(win, T - roll_len + 1, 2):
            roll_q.append(q[e_i, t_i - win : t_i + roll_len])
            roll_occ.append(occ[e_i, t_i - win : t_i + roll_len])
            roll_u.append(u_oh[e_i, t_i - win : t_i + roll_len])

    return {
        "q_hist": torch.tensor(np.stack(q_hist_l), dtype=torch.float32),
        "occ_hist": torch.tensor(np.stack(occ_hist_l), dtype=torch.float32),
        "u_hist": torch.tensor(np.stack(u_hist_l), dtype=torch.float32),
        "q_tgt": torch.tensor(np.stack(q_tgt_l), dtype=torch.float32),
        "occ_tgt": torch.tensor(np.stack(occ_tgt_l), dtype=torch.float32),
        "spd_tgt": torch.tensor(np.stack(spd_tgt_l), dtype=torch.float32),
        "y_loop": torch.tensor(np.stack(yl_tgt_l), dtype=torch.float32),
        "y_v2i": torch.tensor(np.stack(yv_tgt_l), dtype=torch.float32),
        "occ_loop": torch.tensor(np.stack(ol_tgt_l), dtype=torch.float32),
        "act_tgt": torch.tensor(np.stack(act_tgt_l), dtype=torch.long),
        "roll_q": torch.tensor(np.stack(roll_q), dtype=torch.float32),
        "roll_occ": torch.tensor(np.stack(roll_occ), dtype=torch.float32),
        "roll_u": torch.tensor(np.stack(roll_u), dtype=torch.float32),
        "geom": torch.tensor(geom, dtype=torch.float32),
        "adj": torch.tensor(adj, dtype=torch.float32),
        "caps": torch.tensor(caps, dtype=torch.float32),
    }


def _to_cpu_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def _split_train_val_npz(train_npz: dict) -> Tuple[dict, dict]:
    """Hold out ~15% of training episodes for early stopping, leaving D_cal untouched for conformal calibration."""
    E = int(train_npz["q_true"].shape[0])
    if E < 6:
        return train_npz, train_npz
    n_val = max(1, E // 6)
    n_tr = E - n_val
    seq_keys = {"q_true", "occ_true", "y_loop", "occ_loop", "y_v2i", "speed_v2i", "actions"}
    tr_sub, va_sub = {}, {}
    for k, v in train_npz.items():
        if k in seq_keys:
            tr_sub[k] = v[:n_tr]
            va_sub[k] = v[n_tr:]
        else:
            tr_sub[k] = v
            va_sub[k] = v
    return tr_sub, va_sub


def train_and_calibrate_bundle(
    train_npz: dict,
    cal_npz: dict,
    cfg: dict,
    seed: int = 42,
    epochs_override: int | None = None,
    train_baselines: bool = True,
    device_str: str | None = None,
) -> dict:
    """Train ST-PGFM (and optionally all neural baselines + GraphRL controllers) for one seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    win = int(cfg["model"]["history_window"])
    hdim = int(cfg["model"]["hidden_dim"])
    heads = int(cfg["model"]["gat_heads"])
    prior_sigma = float(cfg["model"]["prior_sigma"])
    epochs = int(epochs_override or cfg["model"]["epochs"])
    bsz = int(cfg["model"]["batch_size"])
    lr = float(cfg["model"]["lr"])
    wd = float(cfg["model"]["weight_decay"])
    alpha = float(cfg["model"]["conformal_alpha"])
    cv_p = float(cfg["sensing"]["cv_penetration_default"])
    n_flow_steps = int(cfg["model"]["flow_steps_default"])

    tr_split, va_split = _split_train_val_npz(train_npz)
    tr = build_window_tensors(tr_split, win=win, use_true_mix=True)
    va = build_window_tensors(va_split, win=win, use_true_mix=False)
    ca = build_window_tensors(cal_npz, win=win, use_true_mix=False)

    adj_tr = tr["adj"].to(device)
    geom_tr = tr["geom"].to(device)
    caps_tr_full = tr["caps"].to(device)
    adj_va = va["adj"].to(device)
    geom_va = va["geom"].to(device)
    adj_ca = ca["adj"].to(device)
    geom_ca = ca["geom"].to(device)
    caps_ca = ca["caps"].to(device)
    geom_jitter = 0.08 if float(geom_tr.std().item()) < 1e-3 else 0.0

    ds_tr = TensorDataset(
        tr["q_hist"],
        tr["occ_hist"],
        tr["u_hist"],
        tr["q_tgt"],
        tr["occ_tgt"],
        tr["spd_tgt"],
        tr["y_loop"],
        tr["y_v2i"],
        tr["occ_loop"],
        tr["act_tgt"],
    )
    ds_va = TensorDataset(
        va["q_hist"],
        va["occ_hist"],
        va["u_hist"],
        va["q_tgt"],
        va["occ_tgt"],
        va["spd_tgt"],
        va["y_loop"],
        va["y_v2i"],
        va["occ_loop"],
        va["act_tgt"],
    )
    loader = DataLoader(ds_tr, batch_size=bsz, shuffle=True, drop_last=False)
    val_loader = DataLoader(ds_va, batch_size=bsz, shuffle=False, drop_last=False)

    bundle: Dict[str, object] = {
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "checkpoints": {},
        "thresholds": {},
        "train_logs": {},
    }

    ds_roll = TensorDataset(tr["roll_q"], tr["roll_occ"], tr["roll_u"])
    roll_loader = DataLoader(ds_roll, batch_size=max(32, bsz // 2), shuffle=True, drop_last=False)
    roll_iter = iter(roll_loader)

    # 1. Train ST-PGFM (1-step CFM + 4-step autoregressive rollout consistency) with best-val restoration
    t0 = time.time()
    st_pgfm = STPGFM(hidden_dim=hdim, gat_heads=heads, prior_sigma=prior_sigma).to(device)
    opt = torch.optim.AdamW(st_pgfm.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    last_log = {}
    best_val = float("inf")
    best_ep = 1
    best_state = _to_cpu_state(st_pgfm)
    last_tr_loss = 0.0
    for ep_idx in range(1, epochs + 1):
        st_pgfm.train()
        tr_sum, tr_cnt = 0.0, 0
        for b in loader:
            qh, oh, uh, qt, ot, st, _, _, _, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            try:
                rq, ro, ru = next(roll_iter)
            except StopIteration:
                roll_iter = iter(roll_loader)
                rq, ro, ru = next(roll_iter)
            rq, ro, ru = rq.to(device), ro.to(device), ru.to(device)
            Br = rq.shape[0]

            opt.zero_grad()
            loss_1, last_log = st_pgfm.compute_training_loss(
                qh, oh, uh, geom_tr.unsqueeze(0).expand(B, -1, -1), adj_tr, qt, ot, st,
                geom_jitter=geom_jitter,
            )
            loss_roll = st_pgfm.compute_rollout_loss(
                rq, ro, ru, geom_tr.unsqueeze(0).expand(Br, -1, -1), adj_tr, win=win, rollout_steps=4,
                caps=caps_tr_full.unsqueeze(0).expand(Br, -1, -1),
            )
            loss = loss_1 + 0.8 * loss_roll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(st_pgfm.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss_1.item()) * B
            tr_cnt += B
        sched.step()
        last_tr_loss = tr_sum / max(1, tr_cnt)

        # Clean held-out validation tracking (zero D_cal leakage)
        st_pgfm.eval()
        val_sum, val_cnt = 0.0, 0
        with torch.no_grad():
            for bv in val_loader:
                qh, oh, uh, qt, ot, st, _, _, _, _ = [x.to(device) for x in bv]
                Bv = qh.shape[0]
                v_loss, _ = st_pgfm.compute_training_loss(
                    qh, oh, uh, geom_va.unsqueeze(0).expand(Bv, -1, -1), adj_va, qt, ot, st, geom_jitter=0.0
                )
                val_sum += float(v_loss.item()) * Bv
                val_cnt += Bv
        val_loss = val_sum / max(1, val_cnt)
        if val_loss < best_val:
            best_val = val_loss
            best_ep = ep_idx
            best_state = _to_cpu_state(st_pgfm)

    st_pgfm.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Conformal calibration on independent clean validation split
    st_pgfm.eval()
    s_loop_all, s_v2i_all, s_cross_all = [], [], []
    ds_ca = TensorDataset(
        ca["q_hist"], ca["occ_hist"], ca["u_hist"], ca["y_loop"], ca["occ_loop"], ca["y_v2i"], ca["spd_tgt"]
    )
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz, shuffle=False):
            qh, oh, uh, yl, ol, yv, sp = [x.to(device) for x in b]
            B = qh.shape[0]
            out = st_pgfm.predict_state_and_scores(
                qh,
                oh,
                uh,
                geom_ca.unsqueeze(0).expand(B, -1, -1),
                adj_ca,
                yl,
                ol,
                yv,
                sp,
                caps_ca.unsqueeze(0).expand(B, -1, -1),
                n_steps=n_flow_steps,
                cv_penetration=cv_p,
            )
            s_loop_all.append(out["score_loop"].cpu().numpy().ravel())
            s_v2i_all.append(out["score_v2i"].cpu().numpy().ravel())
            s_cross_all.append(out["score_cross"].cpu().numpy().ravel())

    s_loop_np = np.concatenate(s_loop_all)
    s_v2i_np = np.concatenate(s_v2i_all)
    s_cross_np = np.concatenate(s_cross_all)

    # Calibrate 4-step open-loop rollout safeguard & signed phase-pressure EWMA
    k_roll = 4
    yl_ep = cal_npz["y_loop"]
    ol_ep = cal_npz["occ_loop"]
    yv_ep = cal_npz["y_v2i"]
    sp_ep = cal_npz["speed_v2i"]
    act_ep = cal_npz["actions"]
    E_c, T_c, N_c, _ = yl_ep.shape
    sr_list = []
    sp_list = []
    if T_c > win:
        u_oh_ep = np.zeros((E_c, T_c, N_c, 2), dtype=np.float32)
        for e_i in range(E_c):
            for t_i in range(T_c):
                u_oh_ep[e_i, t_i, np.arange(N_c), act_ep[e_i, t_i]] = 1.0
        with torch.no_grad():
            for e_i in range(E_c):
                if T_c > win + k_roll:
                    ts = list(range(win + k_roll, T_c, 2))
                    qh_r = torch.tensor(np.stack([yl_ep[e_i, t - k_roll - win + 1 : t - k_roll + 1] for t in ts]), dtype=torch.float32, device=device)
                    oh_r = torch.tensor(np.stack([ol_ep[e_i, t - k_roll - win + 1 : t - k_roll + 1] for t in ts]), dtype=torch.float32, device=device)
                    uh_r = torch.tensor(np.stack([u_oh_ep[e_i, t - k_roll - win + 1 : t] for t in ts]), dtype=torch.float32, device=device)
                    yl_r = torch.tensor(np.stack([yl_ep[e_i, t] for t in ts]), dtype=torch.float32, device=device)
                    ol_r = torch.tensor(np.stack([ol_ep[e_i, t] for t in ts]), dtype=torch.float32, device=device)
                    bs = len(ts)
                    _, _, sr_t = st_pgfm.predict_horizon_score(
                        qh_r, oh_r, uh_r,
                        geom_ca.unsqueeze(0).expand(bs, -1, -1), adj_ca,
                        yl_r, ol_r, caps_ca.unsqueeze(0).expand(bs, -1, -1),
                        k_roll=k_roll, n_steps=n_flow_steps,
                    )
                    sr_list.append(sr_t.cpu().numpy().ravel())

                ts_all = list(range(win, T_c))
                qh_p = torch.tensor(np.stack([yl_ep[e_i, t - win : t] for t in ts_all]), dtype=torch.float32, device=device)
                oh_p = torch.tensor(np.stack([ol_ep[e_i, t - win : t] for t in ts_all]), dtype=torch.float32, device=device)
                uh_p = torch.tensor(np.stack([u_oh_ep[e_i, t - win : t] for t in ts_all]), dtype=torch.float32, device=device)
                yl_p = torch.tensor(np.stack([yl_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
                ol_p = torch.tensor(np.stack([ol_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
                yv_p = torch.tensor(np.stack([yv_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
                sv_p = torch.tensor(np.stack([sp_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
                bs_p = len(ts_all)
                out_p = st_pgfm.predict_state_and_scores(
                    qh_p, oh_p, uh_p,
                    geom_ca.unsqueeze(0).expand(bs_p, -1, -1), adj_ca,
                    yl_p, ol_p, yv_p, sv_p,
                    caps_ca.unsqueeze(0).expand(bs_p, -1, -1),
                    n_steps=n_flow_steps, cv_penetration=cv_p,
                )
                sp_seq = out_p["signed_press"].cpu().numpy()
                ema_p = np.zeros(N_c, dtype=np.float32)
                for row_p in sp_seq:
                    ema_p = 0.55 * row_p + 0.45 * ema_p
                    sp_list.append(np.abs(ema_p).copy())

    # Finite-sample Bonferroni conformal quantile: controls joint FPR <= alpha across 5 streams
    alpha_u = alpha / 5.0
    q_lvl = min(0.999, (len(s_loop_np) + 1) * (1.0 - alpha_u) / len(s_loop_np))
    tau_loop_v = float(np.quantile(s_loop_np, q_lvl))
    if sr_list:
        sr_np = np.concatenate(sr_list)
        q_lvl_r = min(0.999, (len(sr_np) + 1) * (1.0 - alpha_u) / len(sr_np))
        tau_roll_v = float(np.quantile(sr_np, q_lvl_r))
    else:
        tau_roll_v = 2.0 * tau_loop_v
    if sp_list:
        sp_np = np.concatenate(sp_list)
        q_lvl_p = min(0.999, (len(sp_np) + 1) * (1.0 - alpha_u) / len(sp_np))
        tau_press_v = float(np.quantile(sp_np, q_lvl_p))
    else:
        tau_press_v = 1.25

    bundle["checkpoints"]["st_pgfm"] = _to_cpu_state(st_pgfm)
    bundle["thresholds"]["st_pgfm"] = {
        "tau_loop": tau_loop_v,
        "tau_v2i": float(np.quantile(s_v2i_np, q_lvl)),
        "tau_cross": float(np.quantile(s_cross_np, q_lvl)),
        "tau_roll": tau_roll_v,
        "tau_press": tau_press_v,
    }
    bundle["train_logs"]["st_pgfm"] = {
        "time_s": time.time() - t0,
        "best_epoch": int(best_ep),
        "best_val_loss": float(best_val),
        "final_train_loss": float(last_tr_loss),
        **last_log,
    }

    if not train_baselines:
        return bundle

    # Helper to calibrate reconstruction-score threshold for neural baselines
    def calibrate_score_threshold(scores_np: np.ndarray) -> float:
        ql = min(0.999, (len(scores_np) + 1) * (1.0 - alpha) / len(scores_np))
        return float(np.quantile(scores_np, ql))

    def train_with_best_val(model_obj: nn.Module, opt_obj: torch.optim.Optimizer, loss_fn, clip_grad: bool = True):
        """Train model for `epochs` with CosineAnnealingLR and restore lowest validation-loss weights."""
        sched_obj = torch.optim.lr_scheduler.CosineAnnealingLR(opt_obj, T_max=max(1, epochs))
        best_v = float("inf")
        best_e = 1
        best_w = _to_cpu_state(model_obj)
        last_tr = 0.0
        for ep_i in range(1, epochs + 1):
            model_obj.train()
            tr_s, tr_c = 0.0, 0
            for batch in loader:
                opt_obj.zero_grad()
                l_val = loss_fn(batch, tr_split=True)
                l_val.backward()
                if clip_grad:
                    torch.nn.utils.clip_grad_norm_(model_obj.parameters(), 2.0)
                opt_obj.step()
                bs_cur = batch[0].shape[0]
                tr_s += float(l_val.item()) * bs_cur
                tr_c += bs_cur
            sched_obj.step()
            last_tr = tr_s / max(1, tr_c)

            model_obj.eval()
            va_s, va_c = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    l_v = loss_fn(batch, tr_split=False)
                    bs_cur = batch[0].shape[0]
                    va_s += float(l_v.item()) * bs_cur
                    va_c += bs_cur
            cur_v = va_s / max(1, va_c)
            if cur_v < best_v:
                best_v = cur_v
                best_e = ep_i
                best_w = _to_cpu_state(model_obj)
        model_obj.load_state_dict({k: v.to(device) for k, v in best_w.items()})
        return int(best_e), float(best_v), float(last_tr)

    # 2. Deterministic AE
    t0 = time.time()
    ae = DeterministicAE(in_dim=18, hidden_dim=64, latent_dim=8).to(device)
    opt_ae = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=wd)

    def _loss_ae(b, tr_split: bool):
        qh, _, uh, qt, _, _, yl, yv, ol, _ = [x.to(device) for x in b]
        B = qh.shape[0]
        g = (geom_tr if tr_split else geom_va).unsqueeze(0).expand(B, -1, -1)
        yf = (0.8 * yl + 0.2 * yv) / Q_SCALE
        inp = torch.cat([yf, ol, uh[:, -1], g], dim=-1)
        return F.mse_loss(ae(inp), qt / Q_SCALE)

    be_ae, bv_ae, lt_ae = train_with_best_val(ae, opt_ae, _loss_ae)
    ae.eval()
    sc_ae = []
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz):
            qh, oh, uh, yl, ol, yv, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            yf = 0.8 * yl + 0.2 * yv
            inp = torch.cat([yf / Q_SCALE, ol, uh[:, -1], geom_ca.unsqueeze(0).expand(B, -1, -1)], dim=-1)
            q_rec = ae(inp) * Q_SCALE
            sc_ae.append(torch.sqrt(((yf - q_rec) ** 2).mean(dim=-1)).cpu().numpy().ravel())
    bundle["checkpoints"]["ae"] = _to_cpu_state(ae)
    bundle["thresholds"]["ae"] = calibrate_score_threshold(np.concatenate(sc_ae))
    bundle["train_logs"]["ae"] = {"time_s": time.time() - t0, "best_epoch": be_ae, "best_val_loss": bv_ae, "final_train_loss": lt_ae}

    # 3. LSTM-VAE
    t0 = time.time()
    lvae = LSTMVAE(hidden_dim=hdim, latent_dim=16).to(device)
    opt_lv = torch.optim.AdamW(lvae.parameters(), lr=lr, weight_decay=wd)

    def _loss_lvae(b, tr_split: bool):
        qh, oh, uh, qt, _, _, yl, yv, _, _ = [x.to(device) for x in b]
        B = qh.shape[0]
        g = (geom_tr if tr_split else geom_va).unsqueeze(0).expand(B, -1, -1)
        yf = 0.8 * yl + 0.2 * yv
        q_hat, mu, logvar = lvae(qh, oh, uh, g, yf)
        rec = F.mse_loss(q_hat / Q_SCALE, qt / Q_SCALE)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        return rec + 0.02 * kl

    be_lv, bv_lv, lt_lv = train_with_best_val(lvae, opt_lv, _loss_lvae)
    lvae.eval()
    sc_lv = []
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz):
            qh, oh, uh, yl, _, yv, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            yf = 0.8 * yl + 0.2 * yv
            q_hat, _, _ = lvae(qh, oh, uh, geom_ca.unsqueeze(0).expand(B, -1, -1), yf)
            sc_lv.append(torch.sqrt(((yf - q_hat) ** 2).mean(dim=-1)).cpu().numpy().ravel())
    bundle["checkpoints"]["lstm_vae"] = _to_cpu_state(lvae)
    bundle["thresholds"]["lstm_vae"] = calibrate_score_threshold(np.concatenate(sc_lv))
    bundle["train_logs"]["lstm_vae"] = {"time_s": time.time() - t0, "best_epoch": be_lv, "best_val_loss": bv_lv, "final_train_loss": lt_lv}

    # 4. DDPM State Denoiser (20 steps)
    t0 = time.time()
    ddpm = DDPMStateFilter(hidden_dim=hdim, gat_heads=heads, n_diff_steps=20).to(device)
    opt_dd = torch.optim.AdamW(ddpm.parameters(), lr=lr, weight_decay=wd)

    def _loss_ddpm(b, tr_split: bool):
        qh, oh, uh, qt, _, _, _, _, _, _ = [x.to(device) for x in b]
        B = qh.shape[0]
        g = (geom_tr if tr_split else geom_va).unsqueeze(0).expand(B, -1, -1)
        return ddpm.compute_loss(qh, oh, uh, g, adj_tr if tr_split else adj_va, qt)

    be_dd, bv_dd, lt_dd = train_with_best_val(ddpm, opt_dd, _loss_ddpm, clip_grad=True)
    ddpm.eval()
    sc_dd = []
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz):
            qh, oh, uh, yl, _, yv, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            yf = 0.8 * yl + 0.2 * yv
            q_hat = ddpm.sample(qh, oh, uh, geom_ca.unsqueeze(0).expand(B, -1, -1), adj_ca)
            sc_dd.append(torch.sqrt(((yf - q_hat) ** 2).mean(dim=-1)).cpu().numpy().ravel())
    bundle["checkpoints"]["ddpm"] = _to_cpu_state(ddpm)
    bundle["thresholds"]["ddpm"] = calibrate_score_threshold(np.concatenate(sc_dd))
    bundle["train_logs"]["ddpm"] = {"time_s": time.time() - t0, "best_epoch": be_dd, "best_val_loss": bv_dd, "final_train_loss": lt_dd}

    # 5. Spatio-Temporal Transformer Imputer
    t0 = time.time()
    st_tf = STTransformerImputer(hidden_dim=hdim, n_heads=heads, n_layers=2).to(device)
    opt_tf = torch.optim.AdamW(st_tf.parameters(), lr=lr, weight_decay=wd)

    def _loss_tf(b, tr_split: bool):
        qh, oh, uh, qt, _, _, _, _, _, _ = [x.to(device) for x in b]
        B = qh.shape[0]
        g = (geom_tr if tr_split else geom_va).unsqueeze(0).expand(B, -1, -1)
        q_hat = st_tf(qh, oh, uh, g, adj_tr if tr_split else adj_va)
        return F.smooth_l1_loss(q_hat / Q_SCALE, qt / Q_SCALE, beta=0.05)

    be_tf, bv_tf, lt_tf = train_with_best_val(st_tf, opt_tf, _loss_tf)
    st_tf.eval()
    sc_tf = []
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz):
            qh, oh, uh, yl, _, yv, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            yf = 0.8 * yl + 0.2 * yv
            q_hat = st_tf(qh, oh, uh, geom_ca.unsqueeze(0).expand(B, -1, -1), adj_ca)
            sc_tf.append(torch.sqrt(((yf - q_hat) ** 2).mean(dim=-1)).cpu().numpy().ravel())
    bundle["checkpoints"]["st_transformer"] = _to_cpu_state(st_tf)
    bundle["thresholds"]["st_transformer"] = calibrate_score_threshold(np.concatenate(sc_tf))
    bundle["train_logs"]["st_transformer"] = {"time_s": time.time() - t0, "best_epoch": be_tf, "best_val_loss": bv_tf, "final_train_loss": lt_tf}

    # 5b. ST-Mamba (Selective State-Space Model + Directed GAT)
    t0 = time.time()
    st_mamba = STMambaImputer(hidden_dim=hdim, gat_heads=heads, d_state=16).to(device)
    opt_mb = torch.optim.AdamW(st_mamba.parameters(), lr=lr, weight_decay=wd)

    def _loss_mb(b, tr_split: bool):
        qh, oh, uh, qt, _, _, _, _, _, _ = [x.to(device) for x in b]
        B = qh.shape[0]
        g = (geom_tr if tr_split else geom_va).unsqueeze(0).expand(B, -1, -1)
        q_hat = st_mamba(qh, oh, uh, g, adj_tr if tr_split else adj_va)
        return F.smooth_l1_loss(q_hat / Q_SCALE, qt / Q_SCALE, beta=0.05)

    be_mb, bv_mb, lt_mb = train_with_best_val(st_mamba, opt_mb, _loss_mb, clip_grad=True)
    st_mamba.eval()
    sc_mb = []
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz):
            qh, oh, uh, yl, _, yv, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            yf = 0.8 * yl + 0.2 * yv
            q_hat = st_mamba(qh, oh, uh, geom_ca.unsqueeze(0).expand(B, -1, -1), adj_ca)
            sc_mb.append(torch.sqrt(((yf - q_hat) ** 2).mean(dim=-1)).cpu().numpy().ravel())
    bundle["checkpoints"]["st_mamba"] = _to_cpu_state(st_mamba)
    bundle["thresholds"]["st_mamba"] = calibrate_score_threshold(np.concatenate(sc_mb))
    bundle["train_logs"]["st_mamba"] = {"time_s": time.time() - t0, "best_epoch": be_mb, "best_val_loss": bv_mb, "final_train_loss": lt_mb}

    # 5c. PI-GNN (Physics-Informed Graph Neural Observer)
    t0 = time.time()
    caps_tr = caps_tr_full
    caps_va_dev = va["caps"].to(device)
    pi_gnn = PIGNNObserver(hidden_dim=hdim, gat_heads=heads).to(device)
    opt_pi = torch.optim.AdamW(pi_gnn.parameters(), lr=lr, weight_decay=wd)

    def _loss_pi(b, tr_split: bool):
        qh, oh, uh, qt, _, _, _, _, _, _ = [x.to(device) for x in b]
        B = qh.shape[0]
        g = (geom_tr if tr_split else geom_va).unsqueeze(0).expand(B, -1, -1)
        c_dev = (caps_tr if tr_split else caps_va_dev).unsqueeze(0).expand(B, -1, -1)
        q_hat = pi_gnn(qh, oh, uh, g, adj_tr if tr_split else adj_va)
        return pi_gnn.compute_physics_loss(q_hat, qh[:, -1], uh[:, -1], qt, c_dev)

    be_pi, bv_pi, lt_pi = train_with_best_val(pi_gnn, opt_pi, _loss_pi, clip_grad=True)
    pi_gnn.eval()
    sc_pi = []
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz):
            qh, oh, uh, yl, _, yv, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            yf = 0.8 * yl + 0.2 * yv
            q_hat = pi_gnn(qh, oh, uh, geom_ca.unsqueeze(0).expand(B, -1, -1), adj_ca)
            sc_pi.append(torch.sqrt(((yf - q_hat) ** 2).mean(dim=-1)).cpu().numpy().ravel())
    bundle["checkpoints"]["pi_gnn"] = _to_cpu_state(pi_gnn)
    bundle["thresholds"]["pi_gnn"] = calibrate_score_threshold(np.concatenate(sc_pi))
    bundle["train_logs"]["pi_gnn"] = {"time_s": time.time() - t0, "best_epoch": be_pi, "best_val_loss": bv_pi, "final_train_loss": lt_pi}

    # 5d. RectifiedFlow-2 (Vanilla 2-step OT Flow Matching without Physics Prior)
    t0 = time.time()
    rf2 = RectifiedFlowFilter(hidden_dim=hdim, gat_heads=heads).to(device)
    opt_rf = torch.optim.AdamW(rf2.parameters(), lr=lr, weight_decay=wd)

    def _loss_rf(b, tr_split: bool):
        qh, oh, uh, qt, _, _, _, _, _, _ = [x.to(device) for x in b]
        B = qh.shape[0]
        g = (geom_tr if tr_split else geom_va).unsqueeze(0).expand(B, -1, -1)
        return rf2.compute_loss(qh, oh, uh, g, adj_tr if tr_split else adj_va, qt)

    be_rf, bv_rf, lt_rf = train_with_best_val(rf2, opt_rf, _loss_rf, clip_grad=True)
    rf2.eval()
    sc_rf = []
    with torch.no_grad():
        for b in DataLoader(ds_ca, batch_size=bsz):
            qh, oh, uh, yl, _, yv, _ = [x.to(device) for x in b]
            B = qh.shape[0]
            yf = 0.8 * yl + 0.2 * yv
            q_hat = rf2.sample(qh, oh, uh, geom_ca.unsqueeze(0).expand(B, -1, -1), adj_ca, n_steps=2)
            sc_rf.append(torch.sqrt(((yf - q_hat) ** 2).mean(dim=-1)).cpu().numpy().ravel())
    bundle["checkpoints"]["rf2"] = _to_cpu_state(rf2)
    bundle["thresholds"]["rf2"] = calibrate_score_threshold(np.concatenate(sc_rf))
    bundle["train_logs"]["rf2"] = {"time_s": time.time() - t0, "best_epoch": be_rf, "best_val_loss": bv_rf, "final_train_loss": lt_rf}

    # 6. Clean GraphRL Policy + Adversarially Trained RobustGraphRL Policy
    for pol_name, adv_noise_std in [("graph_rl", 0.0), ("robust_graph_rl", 0.15)]:
        t0 = time.time()
        pol = GraphPolicyNetwork(hidden_dim=64).to(device)
        opt_p = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=wd)
        for _ in range(max(10, epochs // 2)):
            pol.train()
            for b in loader:
                qh, _, uh, qt, _, _, _, _, _, act_t = [x.to(device) for x in b]
                B = qh.shape[0]
                q_norm = qt / torch.clamp(caps_tr.unsqueeze(0), min=1.0)
                if adv_noise_std > 0.0:
                    q_norm = torch.clamp(q_norm + torch.randn_like(q_norm) * adv_noise_std, 0.0, 1.0)
                c_norm = (caps_tr / 100.0).unsqueeze(0).expand(B, -1, -1)
                feats = torch.cat([q_norm, c_norm, uh[:, -1]], dim=-1)
                opt_p.zero_grad()
                logits = pol(feats, adj_tr)
                loss = F.cross_entropy(logits.view(-1, 2), act_t.view(-1))
                loss.backward()
                opt_p.step()
        bundle["checkpoints"][pol_name] = _to_cpu_state(pol)
        bundle["train_logs"][pol_name] = {"time_s": time.time() - t0}

    return bundle
