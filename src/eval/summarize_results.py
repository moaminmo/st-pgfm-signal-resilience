"""Aggregate multi-seed benchmark outputs and run paired statistical tests."""

from __future__ import annotations

import json
import os
from typing import List

import numpy as np
import pandas as pd
from scipy import stats


def _fmt(mean_val: float, std_val: float, dec: int = 2) -> str:
    if np.isnan(mean_val):
        return "N/A"
    return f"{mean_val:.{dec}f} +/- {std_val:.{dec}f}"


def summarize_table(df: pd.DataFrame, group_cols: List[str], metrics: List[str]) -> pd.DataFrame:
    agg = df.groupby(group_cols)[metrics].agg(["mean", "std"]).reset_index()
    # Flatten MultiIndex columns
    flat_cols = []
    for col in agg.columns:
        if isinstance(col, tuple):
            flat_cols.append(col[0] if col[1] == "" else f"{col[0]}_{col[1]}")
        else:
            flat_cols.append(col)
    agg.columns = flat_cols
    return agg


def main() -> None:
    df = pd.read_csv("results/benchmark_all_runs.csv", keep_default_na=False, na_values=[""])
    os.makedirs("results/tables", exist_ok=True)

    metrics = [
        "mean_queue_veh",
        "p95_queue_veh",
        "avg_travel_time_s",
        "avg_waiting_time_s",
        "throughput_veh",
        "spillback_events",
        "co2_kg",
        "node_f1",
        "node_fpr",
        "node_tpr",
        "mod_loc_f1",
        "det_delay_steps",
        "rmse_attacked",
        "rmse_all",
        "inference_ms_per_step",
    ]

    # 1. Grid 4x4 Main (MaxPressure, standard regime)
    g_main = df[(df["network"] == "grid_4x4") & (df["controller"] == "MaxPressure") & (df["regime"] == "standard") & (df["cv_penetration"] == 0.40)]
    t1 = summarize_table(g_main, ["attack", "method"], metrics)
    t1.to_csv("results/tables/table1_grid_main.csv", index=False)

    # 2. OOD Demand Surge
    g_ood = df[(df["regime"] == "ood_surge")]
    t2 = summarize_table(g_ood, ["method"], metrics)
    t2.to_csv("results/tables/table2_ood_surge.csv", index=False)

    # 3. Arterial 3x4 (Zero-shot transfer vs In-domain vs Baselines)
    a_df = df[(df["network"] == "arterial_3x4")]
    t3 = summarize_table(a_df, ["attack", "method", "regime"], metrics)
    t3.to_csv("results/tables/table3_arterial_transfer.csv", index=False)

    # 4. GraphRL second controller
    rl_df = df[(df["controller"].isin(["GraphRL", "RobustGraphRL"]))]
    t4 = summarize_table(rl_df, ["attack", "controller", "method"], metrics)
    t4.to_csv("results/tables/table4_graph_rl.csv", index=False)

    # 5. Ablations & ODE step sweep & CV sweep
    abl_df = df[df["method"].str.startswith("ST-PGFM") & (df["network"] == "grid_4x4") & (df["controller"] == "MaxPressure") & (df["regime"] == "standard") & (df["cv_penetration"] == 0.40)]
    t5 = summarize_table(abl_df, ["attack", "method"], metrics)
    t5.to_csv("results/tables/table5_ablations.csv", index=False)

    cv_df = df[(df["network"] == "grid_4x4") & (df["attack"].isin(["A1_PolicyFlip", "A4_LoopOnly"])) & (df["method"].isin(["Kalman+Chi2", "MHE-Observer", "DDPM-20", "ST-PGFM"]))]
    t6 = summarize_table(cv_df, ["cv_penetration", "attack", "method"], metrics)
    t6.to_csv("results/tables/table6_cv_sweep.csv", index=False)

    # Paired significance tests (ST-PGFM vs runners-up on grid_4x4 under active attacks)
    sig_results = {}
    atk_only = g_main[g_main["attack"] != "None"]
    higher_is_better = {"node_f1", "node_tpr", "mod_loc_f1", "throughput_veh"}
    for comp in [
        "Unprotected", "Kalman+Chi2", "MHE-Observer", "IsolationForest",
        "Det-AE", "LSTM-VAE", "DDPM-20", "ST-Transformer",
        "ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "RectifiedFlow-2",
    ]:
        sub_p = atk_only[atk_only["method"] == "ST-PGFM"].sort_values(["attack", "seed"])
        sub_c = atk_only[atk_only["method"] == comp].sort_values(["attack", "seed"])
        if len(sub_p) == len(sub_c) and len(sub_p) > 0:
            for col in ["avg_travel_time_s", "mean_queue_veh", "co2_kg", "rmse_attacked", "node_f1", "node_fpr", "mod_loc_f1", "det_delay_steps"]:
                p_vals = sub_p[col].values
                c_vals = sub_c[col].values
                valid = np.isfinite(p_vals) & np.isfinite(c_vals)
                if not np.any(valid):
                    continue
                if col in higher_is_better:
                    diff = p_vals[valid] - c_vals[valid]
                else:
                    diff = c_vals[valid] - p_vals[valid]
                try:
                    _, p_val = stats.wilcoxon(p_vals[valid], c_vals[valid])
                except ValueError:
                    p_val = 1.0
                sig_results.setdefault(comp, {})[col] = {
                    "mean_improvement": float(np.mean(diff)),
                    "wilcoxon_p": float(p_val),
                }

    with open("results/tables/significance_tests.json", "w", encoding="utf-8") as f:
        json.dump(sig_results, f, indent=2)

    # Summarize clean validation vs training generalization gap from saved bundles
    try:
        import torch

        audit = {}
        for net_k in ["grid_4x4", "arterial_3x4"]:
            bpath = f"results/checkpoints/{net_k}_bundle.pt"
            if not os.path.exists(bpath):
                continue
            bobj = torch.load(bpath, map_location="cpu", weights_only=False)
            seeds_d = bobj.get("seeds", {})
            net_audit = {}
            for m_key in ["st_pgfm", "ae", "lstm_vae", "ddpm", "st_transformer", "st_mamba", "pi_gnn", "rf2"]:
                b_eps, v_losses, t_losses = [], [], []
                for sd_bundle in seeds_d.values():
                    lg = sd_bundle.get("train_logs", {}).get(m_key, {})
                    if "best_val_loss" in lg:
                        b_eps.append(float(lg["best_epoch"]))
                        v_losses.append(float(lg["best_val_loss"]))
                        t_losses.append(float(lg["final_train_loss"]))
                if v_losses:
                    v_m = float(np.mean(v_losses))
                    t_m = float(np.mean(t_losses))
                    net_audit[m_key] = {
                        "mean_best_epoch": float(np.mean(b_eps)),
                        "mean_best_val_loss": v_m,
                        "mean_final_train_loss": t_m,
                        "val_to_train_ratio": v_m / max(t_m, 1e-9),
                    }
            audit[net_k] = net_audit
        if audit:
            with open("results/tables/overfitting_audit.json", "w", encoding="utf-8") as f:
                json.dump(audit, f, indent=2)
    except Exception as exc:
        print(f"[WARN] Could not generate overfitting_audit.json: {exc}")

    # Print readable console summary for inspection
    print("\n=== GRID 4x4 MAIN SUMMARY (Mean across 5 seeds) ===")
    for atk in ["None", "A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly", "A4_V2IOnly"]:
        print(f"\n-- Attack: {atk} --")
        sub = t1[t1["attack"] == atk].sort_values("avg_travel_time_s_mean")
        for _, r in sub.iterrows():
            print(
                f"  {r['method']:15s} | ATT={r['avg_travel_time_s_mean']:.1f}s | Thr={r['throughput_veh_mean']:.0f} | Q={r['mean_queue_veh_mean']:.2f} "
                f"| Spill={r['spillback_events_mean']:.0f} | CO2={r['co2_kg_mean']:.0f}kg | F1={r['node_f1_mean']:.3f} | ModF1={r['mod_loc_f1_mean']:.3f} "
                f"| FPR={r['node_fpr_mean']:.3f} | RMSE_atk={r['rmse_attacked_mean']:.2f} | ms={r['inference_ms_per_step_mean']:.2f}"
            )

    print("\n=== OOD SURGE (No Attack, +35% Peak Demand) ===")
    for _, r in t2.iterrows():
        print(f"  {r['method']:15s} | FPR={r['node_fpr_mean']:.4f} | ATT={r['avg_travel_time_s_mean']:.1f}s | Q={r['mean_queue_veh_mean']:.2f}")

    print("\n=== ZERO-SHOT TRANSFER (grid_4x4 -> arterial_3x4) vs IN-DOMAIN ===")
    for _, r in t3[t3["attack"].isin(["None", "A1_PolicyFlip", "A3_Coordinated", "A4_LoopOnly"])].iterrows():
        print(
            f"  {r['attack']:14s} | {r['method']:13s} ({r['regime']:18s}) | ATT={r['avg_travel_time_s_mean']:.1f}s "
            f"| Q={r['mean_queue_veh_mean']:.2f} | F1={r['node_f1_mean']:.3f} | RMSE_atk={r['rmse_attacked_mean']:.2f}"
        )

    print("\n=== GRAPH-RL SECOND CONTROLLER ===")
    for _, r in t4.iterrows():
        print(
            f"  {r['attack']:14s} | {r['controller']:13s} + {r['method']:11s} | ATT={r['avg_travel_time_s_mean']:.1f}s "
            f"| Q={r['mean_queue_veh_mean']:.2f} | CO2={r['co2_kg_mean']:.0f}kg"
        )

    print("\n=== ABLATIONS (grid_4x4) ===")
    for _, r in t5.iterrows():
        print(
            f"  {r['attack']:14s} | {r['method']:14s} | ATT={r['avg_travel_time_s_mean']:.1f}s | Q={r['mean_queue_veh_mean']:.2f} "
            f"| F1={r['node_f1_mean']:.3f} | ModF1={r['mod_loc_f1_mean']:.3f} | RMSE_atk={r['rmse_attacked_mean']:.2f} | ms={r['inference_ms_per_step_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
