"""Recalibrate conformal thresholds on held-out calibration splits for saved checkpoints."""

from __future__ import annotations

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.modal_jobs.train_pipeline import build_window_tensors
from src.models.st_pgfm import STPGFM


def calibrate_stpgfm_thresholds(
    model: STPGFM,
    cal_npz: dict,
    cfg: dict,
    device: str = "cpu",
    k_roll: int = 4,
) -> dict:
    """Compute Bonferroni split-conformal thresholds on held-out calibration episodes."""
    win = int(cfg["model"]["history_window"])
    alpha = float(cfg["model"]["conformal_alpha"])
    cv_p = float(cfg["sensing"]["cv_penetration_default"])
    n_steps = int(cfg["model"]["flow_steps_default"])

    ca = build_window_tensors(cal_npz, win=win, use_true_mix=False)
    ds_ca = TensorDataset(
        ca["q_hist"], ca["occ_hist"], ca["u_hist"], ca["y_loop"], ca["occ_loop"], ca["y_v2i"], ca["spd_tgt"]
    )
    loader = DataLoader(ds_ca, batch_size=256, shuffle=False)
    geom_ca = ca["geom"].to(device)
    adj_ca = ca["adj"].to(device)
    caps_ca = ca["caps"].to(device)

    model.eval()
    sl, sv, sc = [], [], []
    with torch.no_grad():
        for qh, oh, uh, yl, ol, yv, sp in loader:
            qh, oh, uh = qh.to(device), oh.to(device), uh.to(device)
            yl, ol, yv, sp = yl.to(device), ol.to(device), yv.to(device), sp.to(device)
            B = qh.shape[0]
            out = model.predict_state_and_scores(
                qh, oh, uh,
                geom_ca.unsqueeze(0).expand(B, -1, -1),
                adj_ca,
                yl, ol, yv, sp,
                caps_ca.unsqueeze(0).expand(B, -1, -1),
                n_steps=n_steps,
                cv_penetration=cv_p,
            )
            sl.append(out["score_loop"].cpu().numpy().ravel())
            sv.append(out["score_v2i"].cpu().numpy().ravel())
            sc.append(out["score_cross"].cpu().numpy().ravel())

    # Calibrate K-step open-loop rollout & smoothed signed-pressure score 1:1 with STPGFMDefender.step
    yl_ep = cal_npz["y_loop"]
    ol_ep = cal_npz["occ_loop"]
    yv_ep = cal_npz["y_v2i"]
    sp_ep = cal_npz["speed_v2i"]
    act_ep = cal_npz["actions"]
    E, T, N, _ = yl_ep.shape
    u_oh_ep = np.zeros((E, T, N, 2), dtype=np.float32)
    for e_i in range(E):
        for t_i in range(T):
            u_oh_ep[e_i, t_i, np.arange(N), act_ep[e_i, t_i]] = 1.0

    sr_list = []
    sp_list = []
    with torch.no_grad():
        for e_i in range(E):
            if T > win + k_roll:
                ts = list(range(win + k_roll, T, 2))
                qh_r = torch.tensor(
                    np.stack([yl_ep[e_i, t - k_roll - win + 1 : t - k_roll + 1] for t in ts]),
                    dtype=torch.float32,
                    device=device,
                )
                oh_r = torch.tensor(
                    np.stack([ol_ep[e_i, t - k_roll - win + 1 : t - k_roll + 1] for t in ts]),
                    dtype=torch.float32,
                    device=device,
                )
                uh_r = torch.tensor(
                    np.stack([u_oh_ep[e_i, t - k_roll - win + 1 : t] for t in ts]),
                    dtype=torch.float32,
                    device=device,
                )
                yl_r = torch.tensor(np.stack([yl_ep[e_i, t] for t in ts]), dtype=torch.float32, device=device)
                ol_r = torch.tensor(np.stack([ol_ep[e_i, t] for t in ts]), dtype=torch.float32, device=device)
                bs = len(ts)
                _, _, s_roll = model.predict_horizon_score(
                    qh_r, oh_r, uh_r,
                    geom_ca.unsqueeze(0).expand(bs, -1, -1),
                    adj_ca,
                    yl_r, ol_r,
                    caps_ca.unsqueeze(0).expand(bs, -1, -1),
                    k_roll=k_roll,
                    n_steps=n_steps,
                )
                sr_list.append(s_roll.cpu().numpy().ravel())

            # Trajectory-wise sequential signed phase-pressure EWMA (matches online step)
            ts_all = list(range(win, T))
            qh_p = torch.tensor(np.stack([yl_ep[e_i, t - win : t] for t in ts_all]), dtype=torch.float32, device=device)
            oh_p = torch.tensor(np.stack([ol_ep[e_i, t - win : t] for t in ts_all]), dtype=torch.float32, device=device)
            uh_p = torch.tensor(np.stack([u_oh_ep[e_i, t - win : t] for t in ts_all]), dtype=torch.float32, device=device)
            yl_p = torch.tensor(np.stack([yl_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
            ol_p = torch.tensor(np.stack([ol_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
            yv_p = torch.tensor(np.stack([yv_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
            sv_p = torch.tensor(np.stack([sp_ep[e_i, t] for t in ts_all]), dtype=torch.float32, device=device)
            bs_p = len(ts_all)
            out_p = model.predict_state_and_scores(
                qh_p, oh_p, uh_p,
                geom_ca.unsqueeze(0).expand(bs_p, -1, -1),
                adj_ca,
                yl_p, ol_p, yv_p, sv_p,
                caps_ca.unsqueeze(0).expand(bs_p, -1, -1),
                n_steps=n_steps,
                cv_penetration=cv_p,
            )
            sp_seq = out_p["signed_press"].cpu().numpy()
            ema_p = np.zeros(N, dtype=np.float32)
            for row_p in sp_seq:
                ema_p = 0.55 * row_p + 0.45 * ema_p
                sp_list.append(np.abs(ema_p).copy())

    sl_np = np.concatenate(sl)
    sv_np = np.concatenate(sv)
    sc_np = np.concatenate(sc)
    sp_np = np.concatenate(sp_list)
    alpha_u = alpha / 5.0
    q_lvl = min(0.999, (len(sl_np) + 1) * (1.0 - alpha_u) / len(sl_np))
    q_lvl_p = min(0.999, (len(sp_np) + 1) * (1.0 - alpha_u) / len(sp_np))
    if sr_list:
        sr_np = np.concatenate(sr_list)
        q_lvl_r = min(0.999, (len(sr_np) + 1) * (1.0 - alpha_u) / len(sr_np))
        tau_roll_v = float(np.quantile(sr_np, q_lvl_r))
    else:
        tau_roll_v = 2.0 * float(np.quantile(sl_np, q_lvl))
    return {
        "tau_loop": float(np.quantile(sl_np, q_lvl)),
        "tau_v2i": float(np.quantile(sv_np, q_lvl)),
        "tau_cross": float(np.quantile(sc_np, q_lvl)),
        "tau_roll": tau_roll_v,
        "tau_press": float(np.quantile(sp_np, q_lvl_p)),
    }


def recalibrate_bundle(bundle_path: str, cal_npz_path: str, cfg: dict) -> None:
    bundle_all = torch.load(bundle_path, map_location="cpu", weights_only=False)
    cal_npz = dict(np.load(cal_npz_path))
    hdim = int(cfg["model"]["hidden_dim"])
    heads = int(cfg["model"]["gat_heads"])
    prior_sigma = float(cfg["model"]["prior_sigma"])

    for seed, b in bundle_all["seeds"].items():
        model = STPGFM(hidden_dim=hdim, gat_heads=heads, prior_sigma=prior_sigma)
        model.load_state_dict(b["checkpoints"]["st_pgfm"])
        b["thresholds"]["st_pgfm"] = calibrate_stpgfm_thresholds(model, cal_npz, cfg, device="cpu")
        print(f"  {bundle_path} seed={seed} -> {b['thresholds']['st_pgfm']}")

    torch.save(bundle_all, bundle_path)


def main() -> None:
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    recalibrate_bundle("results/checkpoints/grid_4x4_bundle.pt", "data/grid_4x4_cal.npz", cfg)
    recalibrate_bundle("results/checkpoints/arterial_3x4_bundle.pt", "data/arterial_3x4_cal.npz", cfg)


if __name__ == "__main__":
    main()
