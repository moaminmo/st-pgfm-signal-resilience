"""Quantitative transportation, security localization, and state estimation metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np


def _safe_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else 0.0


def compute_detection_metrics(
    node_flags: np.ndarray,
    node_gt: np.ndarray,
    mod_flags: np.ndarray,
    mod_gt: np.ndarray,
    t_start: int,
    t_end: int,
    warmup: int = 3,
) -> Dict[str, float]:
    """Compute node-level TPR/FPR/F1, modality localization F1, and detection delay."""
    nf = node_flags[warmup:]
    ng = node_gt[warmup:]
    mf = mod_flags[warmup:]
    mg = mod_gt[warmup:]

    tp = int(np.sum((nf == 1) & (ng == 1)))
    fp = int(np.sum((nf == 1) & (ng == 0)))
    tn = int(np.sum((nf == 0) & (ng == 0)))
    fn = int(np.sum((nf == 0) & (ng == 1)))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    f1 = _safe_f1(tp, fp, fn) if (tp + fn) > 0 else np.nan

    # Modality localization [Loop vs. V2I]
    m_tp = int(np.sum((mf == 1) & (mg == 1)))
    m_fp = int(np.sum((mf == 1) & (mg == 0)))
    m_fn = int(np.sum((mf == 0) & (mg == 1)))
    mod_f1 = _safe_f1(m_tp, m_fp, m_fn) if (m_tp + m_fn) > 0 else np.nan

    # Detection delay (steps from attack onset to first alarm on an attacked node)
    det_delay = np.nan
    if t_start >= 0 and t_end > t_start:
        atk_slice = (node_flags[t_start:t_end] == 1) & (node_gt[t_start:t_end] == 1)
        any_hit = np.any(atk_slice, axis=1)
        hits = np.where(any_hit)[0]
        det_delay = float(hits[0]) if len(hits) > 0 else float(t_end - t_start)

    return {
        "node_tpr": tpr,
        "node_fpr": fpr,
        "node_f1": f1,
        "mod_loc_f1": mod_f1,
        "det_delay_steps": det_delay,
    }


def compute_estimation_metrics(
    q_est: np.ndarray,
    q_true: np.ndarray,
    node_gt: np.ndarray,
    warmup: int = 3,
) -> Dict[str, float]:
    """Compute queue state estimation RMSE/MAE overall and during active attacks."""
    qe = q_est[warmup:]
    qt = q_true[warmup:]
    ng = node_gt[warmup:]

    rmse_all = float(np.sqrt(np.mean((qe - qt) ** 2)))
    mae_all = float(np.mean(np.abs(qe - qt)))

    atk_mask = ng == 1
    if np.any(atk_mask):
        rmse_atk = float(np.sqrt(np.mean((qe[atk_mask] - qt[atk_mask]) ** 2)))
        mae_atk = float(np.mean(np.abs(qe[atk_mask] - qt[atk_mask])))
    else:
        rmse_atk = rmse_all
        mae_atk = mae_all

    return {
        "rmse_all": rmse_all,
        "mae_all": mae_all,
        "rmse_attacked": rmse_atk,
        "mae_attacked": mae_atk,
    }
