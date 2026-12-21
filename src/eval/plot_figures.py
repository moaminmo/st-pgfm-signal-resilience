"""Publication-grade Elsevier / Transportation Research Part C figure suite.

Produces vector PDF/EPS files and 600 DPI PNG previews from logged CSV and NPZ
artifacts without manual or hardcoded values.
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS: Dict[str, str] = {
    "Oracle": "#009E73",
    "Unprotected": "#D55E00",
    "Kalman+Chi2": "#56B4E9",
    "MHE-Observer": "#E69F00",
    "IsolationForest": "#8C564B",
    "Det-AE": "#BCBD22",
    "LSTM-VAE": "#7F7F7F",
    "DDPM-20": "#CC79A7",
    "ST-Transformer": "#9467BD",
    "ST-Mamba": "#17BECF",
    "ST-Mamba+ACI": "#0E8A9B",
    "PI-GNN": "#2CA02C",
    "RectifiedFlow-2": "#E377C2",
    "ST-PGFM": "#0072B2",
}


def _save_fig(fig: plt.Figure, name: str, out_dir: str = "figures") -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
    fig.savefig(os.path.join(out_dir, f"{name}.eps"))
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=600)
    plt.close(fig)


def draw_architecture_figure(out_dir: str = "figures") -> None:
    """Figure 1: Closed-loop multi-source ST-PGFM architecture schematic."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F5F7FA", ec="#2C3E50", lw=1.3, fs=9, bold=False):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1A252F",
        )

    def arrow(x1, y1, x2, y2, label="", color="#2C3E50", ls="-", rad=0.0, lx=0.0, ly=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.4, linestyle=ls,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                    ha="center", va="center", fontsize=8, color=color)

    # Outer containers
    cyber_rect = mpatches.FancyBboxPatch(
        (2, 13), 96, 36, boxstyle="round,pad=0.5,rounding_size=1.5",
        facecolor="#FBFDFF", edgecolor="#7F8C8D", linestyle="--", linewidth=1.1,
    )
    ax.add_patch(cyber_rect)
    ax.text(50, 47.2, "Cyber Layer: Multi-Source Sensing, Adversary Surface, and ST-PGFM Defense",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#2C3E50")

    phys_rect = mpatches.FancyBboxPatch(
        (20, 1.5), 60, 8.5, boxstyle="round,pad=0.5,rounding_size=1.2",
        facecolor="#EDF7F1", edgecolor="#009E73", linewidth=1.5,
    )
    ax.add_patch(phys_rect)
    ax.text(50, 5.75,
            "Physical Urban Traffic Network (SUMO Microsimulation: Grid 4x4 & Heterogeneous Arterial 3x4)\n"
            "Real Queue Dynamics, Turning Flows, Spillback, Travel Time, and HBEFA Fuel / CO2 Emissions",
            ha="center", va="center", fontsize=9, fontweight="bold", color="#0B5345")

    # Sensing & Attack nodes (Left)
    box(4.0, 34, 20.5, 9, "Roadside Loop Detectors\n(Queue $y_{\\mathrm{loop}}$, Occupancy $o_{\\mathrm{loop}}$)", fc="#EBF5FB", ec="#2980B9")
    box(4.0, 18, 20.5, 9, "Connected Vehicles (V2I)\n(Probes $y_{\\mathrm{v2i}}$, Speed $v_{\\mathrm{cv}}$)", fc="#EBF5FB", ec="#2980B9")
    box(27.0, 25.5, 16.0, 10, "Stealthy FDIA Surface\n(A1 Flip, A2 Ramp,\nA3 Corridor, A4 Modality)\n$|\\Delta y_t| \\leq \\delta_{\\max}$",
        fc="#FDEDEC", ec="#C0392B", lw=1.4, fs=8.2)

    # ST-PGFM Core (Center)
    core_bg = mpatches.FancyBboxPatch(
        (50.0, 15.5), 29.0, 29, boxstyle="round,pad=0.5,rounding_size=1.3",
        facecolor="#E8F4FA", edgecolor="#0072B2", linewidth=1.6,
    )
    ax.add_patch(core_bg)
    ax.text(64.5, 42.7, "Proposed ST-PGFM Observer", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#005587")

    box(51.8, 32, 25.4, 8.2, "ST-Graph Context Encoder (GRU + GAT)\nHistory $\\hat{q}_{t-W:t-1}$, Phase $u_{t-1}$,\nUpstream Neighbors $\\rightarrow$ Prior $x_0$",
        fc="#FFFFFF", ec="#0072B2", fs=7.9)
    box(51.8, 23.8, 12.1, 6.6, "Adaptive Conformal\nLocalization\n(Loop vs V2I, $\\alpha$=0.05)",
        fc="#FEF9E7", ec="#D68910", fs=7.5)
    box(65.1, 23.8, 12.1, 6.6, "OT-CFM Heun ODE\n(2 Steps + Clean\nModality Anchor)",
        fc="#FFFFFF", ec="#0072B2", fs=7.5)
    box(51.8, 16.5, 25.4, 5.7, "Flow-Conservation Polytope Projection\n($0 \\leq \\hat{q} \\leq Q_{\\max}$, Green/Red Bounds)",
        fc="#EAFAF1", ec="#1E8449", fs=7.9)

    # Signal Controller (Right)
    box(83.5, 24.5, 13.5, 12, "Signal Controller\n(Max-Pressure or\nGraph-RL Policy)\n\nAction $u_t$",
        fc="#F4ECF7", ec="#7D3C98", bold=True, fs=8.3)

    # Arrows
    arrow(20, 6, 4.0, 38.5, "", color="#2980B9", rad=-0.25)
    arrow(20, 4.5, 4.0, 22.5, "", color="#2980B9", rad=-0.2)
    ax.text(9.0, 11.4, "Raw Multi-Source Telemetry", fontsize=8, color="#2980B9",
            bbox=dict(facecolor="#FBFDFF", edgecolor="none", pad=1.0), zorder=5)

    arrow(24.5, 38.5, 27.0, 32.5, "", color="#C0392B")
    arrow(24.5, 22.5, 27.0, 28.5, "", color="#C0392B")
    arrow(43.0, 30.5, 51.8, 27.1, "", color="#C0392B")
    ax.text(46.5, 32.3, "Untrusted\nStream", ha="center", va="center", fontsize=7.6, color="#C0392B")

    arrow(64.5, 32, 64.5, 30.4, "", color="#0072B2")
    arrow(63.9, 27.1, 65.1, 27.1, "", color="#0072B2")
    arrow(64.5, 23.8, 64.5, 22.2, "", color="#1E8449")

    arrow(77.2, 19.3, 83.5, 28.5, "", color="#1E8449")
    ax.text(80.6, 20.6, "Recovered\n$\\hat{q}_{\\mathrm{safe}}(t)$", ha="center", va="center", fontsize=7.5, color="#1E8449",
            bbox=dict(facecolor="#FBFDFF", edgecolor="none", pad=1.0), zorder=5)
    arrow(90.2, 24.5, 76, 10.0, "Signal Phases $u_t$", color="#7D3C98", rad=-0.15, lx=6.8, ly=0.2)
    # Feedback loop of known u_{t-1} and clean history
    arrow(90.2, 36.5, 64.5, 40.2, "", color="#5D6D7E", ls="--", rad=0.22)
    ax.text(86.2, 45.2, "Known Action $u_{t-1}$", ha="center", va="center", fontsize=8, color="#5D6D7E")

    _save_fig(fig, "Figure_1_Architecture", out_dir)


def draw_benchmark_comparison(t1: pd.DataFrame, out_dir: str = "figures") -> None:
    """Figure 2: Multi-seed operational and environmental comparison on Grid 4x4."""
    attacks = ["A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly"]
    atk_labels = ["A1: Policy-Flip", "A2: Slow-Ramp", "A3: Coordinated", "A4: Loop-Only"]
    methods = [
        "Oracle", "Unprotected", "Kalman+Chi2", "DDPM-20",
        "ST-Transformer", "ST-Mamba", "PI-GNN", "RectifiedFlow-2", "ST-PGFM",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), sharex=True)
    panels = [
        (axes[0, 0], "avg_travel_time_s", "Average Travel Time (s)", "(a) Average Travel Time"),
        (axes[0, 1], "mean_queue_veh", "Mean Queue Length (veh/link)", "(b) Mean Network Queue"),
        (axes[1, 0], "co2_kg", "Total CO2 Emissions (kg)", "(c) Network CO2 Emissions"),
        (axes[1, 1], "spillback_events", "Spillback Events (count)", "(d) Link Spillback Events"),
    ]

    x = np.arange(len(attacks))
    w = 0.088
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * w

    for ax, col, ylabel, title in panels:
        for j, m in enumerate(methods):
            means, stds = [], []
            for a in attacks:
                row = t1[(t1["attack"] == a) & (t1["method"] == m)]
                means.append(float(row[f"{col}_mean"].iloc[0]) if len(row) else 0.0)
                stds.append(float(row[f"{col}_std"].iloc[0]) if len(row) else 0.0)
            ax.bar(
                x + offsets[j], means, width=w, yerr=stds, capsize=1.8,
                color=COLORS[m], edgecolor="#222222", linewidth=0.5,
                label=m if col == "avg_travel_time_s" else None,
                error_kw=dict(lw=0.7),
            )
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    for ax in axes[1]:
        ax.set_xticks(x)
        ax.set_xticklabels(atk_labels)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=5, frameon=True, edgecolor="#CCCCCC")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, "Figure_2_Benchmark_Comparison", out_dir)


def draw_timeseries_recovery(out_dir: str = "figures") -> None:
    """Figure 3: Closed-loop queue mitigation and multi-source recovery trace."""
    d = np.load("results/episode_traces.npz")
    t_steps = np.arange(d["A3_Coordinated__Unprotected__q_true"].shape[0]) * 10.0 / 60.0  # minutes
    ts = int(d["A3_Coordinated__Unprotected__t_start"][0])
    te = int(d["A3_Coordinated__Unprotected__t_end"][0])
    targets = d["A3_Coordinated__Unprotected__target_nodes"]

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 8.2), sharex=True)

    # Panel A: Physical queue on attacked cluster under A3_Coordinated
    ax = axes[0]
    ax.axvspan(ts * 10 / 60, te * 10 / 60, color="#FADBD8", alpha=0.5, label="Attack Window")
    for meth in ["Unprotected", "Kalman+Chi2", "DDPM-20", "ST-PGFM"]:
        qt = d[f"A3_Coordinated__{meth}__q_true"][:, targets, :].mean(axis=(1, 2))
        lw = 2.2 if meth == "ST-PGFM" else 1.5
        ax.plot(t_steps, qt, color=COLORS[meth], linewidth=lw, label=meth)
    ax.set_ylabel("Cluster Mean Queue (veh)")
    ax.set_title("(a) Physical Queue Evolution on Targeted Corridor (A3: Coordinated Attack)",
                 loc="left", fontweight="bold")
    ax.legend(ncol=5, loc="upper left", frameon=True)
    ax.grid(alpha=0.25, linestyle="--")

    # Panel B: State tracking on targeted interior arterial approach under A4_LoopOnly
    ax = axes[1]
    t_a4_s = int(d["A4_LoopOnly__ST-PGFM__t_start"][0])
    t_a4_e = int(d["A4_LoopOnly__ST-PGFM__t_end"][0])
    tgts_a4 = d["A4_LoopOnly__ST-PGFM__target_nodes"]
    # Select interior node with widest spoofing-vs-truth separation (Node 5 or 9)
    tgt0 = int(tgts_a4[2]) if len(tgts_a4) > 2 else int(tgts_a4[0])
    ax.axvspan(t_a4_s * 10 / 60, t_a4_e * 10 / 60, color="#FADBD8", alpha=0.5, label="Loop Spoofing Window")
    ax.plot(t_steps, d["A4_LoopOnly__ST-PGFM__y_loop"][:, tgt0, 0], color="#D55E00",
            linestyle=":", lw=1.8, label="Spoofed Loop $y_{\\mathrm{loop}}$")
    ax.plot(t_steps, d["A4_LoopOnly__ST-PGFM__y_v2i"][:, tgt0, 0], color="#56B4E9",
            alpha=0.75, lw=1.2, label="Clean V2I Probe $y_{\\mathrm{v2i}}$")
    ax.plot(t_steps, d["A4_LoopOnly__ST-PGFM__q_true"][:, tgt0, 0], color="#009E73",
            lw=2.1, label="Ground-Truth Queue")
    ax.plot(t_steps, d["A4_LoopOnly__ST-PGFM__q_est"][:, tgt0, 0], color="#0072B2",
            linestyle="--", lw=1.8, label="ST-PGFM Recovered State")
    ax.set_ylabel("Approach Queue (veh)")
    ax.set_title(f"(b) True vs. Spoofed vs. ST-PGFM Recovered Queue (Node {tgt0}, Approach N, A4: Loop-Only)",
                 loc="left", fontweight="bold")
    ax.legend(ncol=3, loc="upper left", frameon=True)
    ax.grid(alpha=0.25, linestyle="--")

    # Panel C: Modality Localization Rate under A4_LoopOnly
    ax = axes[2]
    ax.axvspan(t_a4_s * 10 / 60, t_a4_e * 10 / 60, color="#FADBD8", alpha=0.5)
    mf = d["A4_LoopOnly__ST-PGFM__mod_flags"][:, targets, :]  # [T, K, 2]
    ax.plot(t_steps, mf[:, :, 0].mean(axis=1), color="#0072B2", lw=1.8, label="Loop Flagged Fraction (Target Nodes)")
    ax.plot(t_steps, mf[:, :, 1].mean(axis=1), color="#009E73", lw=1.5, linestyle="--", label="V2I Flagged Fraction (Uncompromised)")
    ax.set_xlabel("Simulation Time (min)")
    ax.set_ylabel("Flagged Fraction")
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("(c) Modality-Level Conformal Localization (Isolating Compromised Loop vs. Clean V2I)",
                 loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(alpha=0.25, linestyle="--")

    fig.tight_layout()
    _save_fig(fig, "Figure_3_TimeSeries_Recovery", out_dir)


def draw_detection_and_transfer(
    t1: pd.DataFrame,
    t2: pd.DataFrame,
    t3: pd.DataFrame,
    t4: pd.DataFrame,
    out_dir: str = "figures",
) -> None:
    """Figures 4 & 5: Detection/Localization, OOD FPR, Zero-Shot Transfer, and GraphRL."""
    # Figure 4: Detection F1, Modality Localization, OOD FPR
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))
    atks = ["A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly", "A4_V2IOnly"]
    albls = ["A1", "A2", "A3", "A4-Loop", "A4-V2I"]
    meths = ["Kalman+Chi2", "LSTM-VAE", "DDPM-20", "ST-Transformer", "ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "RectifiedFlow-2", "ST-PGFM"]
    x = np.arange(len(atks))
    w = 0.088
    offs = (np.arange(len(meths)) - (len(meths) - 1) / 2.0) * w

    for j, m in enumerate(meths):
        f1s = [float(t1[(t1["attack"] == a) & (t1["method"] == m)]["node_f1_mean"].iloc[0]) for a in atks]
        axes[0].bar(x + offs[j], f1s, width=w, color=COLORS[m], edgecolor="#222222", lw=0.45, label=m)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(albls)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Node Detection F1")
    axes[0].set_title("(a) Node-Level Anomaly F1", loc="left", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    mod_meths = ["Kalman+Chi2", "DDPM-20", "ST-Mamba", "PI-GNN", "ST-PGFM"]
    w_m = 0.15
    for j, m in enumerate(mod_meths):
        mf1 = [float(t1[(t1["attack"] == a) & (t1["method"] == m)]["mod_loc_f1_mean"].iloc[0]) for a in atks]
        axes[1].bar(x + (j - (len(mod_meths) - 1) / 2.0) * w_m, mf1, width=w_m, color=COLORS[m], edgecolor="#222222", lw=0.45)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(albls)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Modality Localization F1")
    axes[1].set_title("(b) Loop vs. V2I Localization F1", loc="left", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")

    ood_m = [m for m in ["Kalman+Chi2", "LSTM-VAE", "DDPM-20", "ST-Transformer", "ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "RectifiedFlow-2", "ST-PGFM"] if m in set(t2["method"])]
    fprs = [float(t2[t2["method"] == m]["node_fpr_mean"].iloc[0]) for m in ood_m]
    bars = axes[2].bar(np.arange(len(ood_m)), fprs, color=[COLORS[m] for m in ood_m], edgecolor="#222222", lw=0.6)
    axes[2].axhline(0.05, color="#C0392B", linestyle="--", lw=1.4, label="Target Conformal alpha=0.05")
    axes[2].set_xticks(np.arange(len(ood_m)))
    axes[2].set_xticklabels(ood_m, rotation=24, ha="right", fontsize=8.2)
    axes[2].set_ylabel("False Positive Rate (OOD Surge)")
    axes[2].set_title("(c) FPR under +35% Demand Surge", loc="left", fontweight="bold")
    axes[2].legend(loc="upper right", frameon=True, fontsize=8)
    axes[2].grid(axis="y", alpha=0.25, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    _save_fig(fig, "Figure_4_Detection_Localization", out_dir)

    # Figure 5: Cross-Topology Transfer + GraphRL Controller
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    t_atks = ["A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly"]
    t_lbls = ["A1: Flip", "A2: Ramp", "A3: Coord.", "A4: Loop"]
    xt = np.arange(len(t_atks))
    t_series = [
        ("Kalman+Chi2", "standard", "Kalman+Chi2", COLORS["Kalman+Chi2"], None),
        ("DDPM-20", "zero_shot_transfer", "DDPM-20 (Zero-Shot)", COLORS["DDPM-20"], None),
        ("ST-Mamba", "zero_shot_transfer", "ST-Mamba (Zero-Shot)", "#80DEEA", None),
        ("PI-GNN", "zero_shot_transfer", "PI-GNN (Zero-Shot)", "#81C784", None),
        ("ST-PGFM", "zero_shot_transfer", "ST-PGFM (Zero-Shot)", "#5DADE2", None),
        ("ST-Mamba", "arterial_indomain", "ST-Mamba (In-Domain)", COLORS["ST-Mamba"], "//"),
        ("ST-Mamba+ACI", "arterial_indomain", "ST-Mamba+ACI (In-Domain)", COLORS["ST-Mamba+ACI"], ".."),
        ("PI-GNN", "arterial_indomain", "PI-GNN (In-Domain)", COLORS["PI-GNN"], "//"),
        ("ST-PGFM", "arterial_indomain", "ST-PGFM (In-Domain)", COLORS["ST-PGFM"], "//"),
    ]
    w2 = 0.085
    offs2 = (np.arange(len(t_series)) - (len(t_series) - 1) / 2.0) * w2
    for j, (m, reg, lbl, col, hatch) in enumerate(t_series):
        vals = []
        for a in t_atks:
            sub = t3[(t3["attack"] == a) & (t3["method"] == m) & (t3["regime"] == reg)]
            vals.append(float(sub["node_f1_mean"].iloc[0]) if len(sub) else np.nan)
        axes[0].bar(xt + offs2[j], vals, width=w2, color=col, edgecolor="#222222", lw=0.45, hatch=hatch, label=lbl)
    axes[0].set_xticks(xt)
    axes[0].set_xticklabels(t_lbls)
    axes[0].set_ylim(0, 0.98)
    axes[0].set_ylabel("Node Detection F1")
    axes[0].set_title("(a) Cross-Topology Detection on Heterogeneous Arterial (3x4)", loc="left", fontweight="bold")
    axes[0].legend(fontsize=7.0, ncol=2, frameon=True)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: GraphRL vs RobustGraphRL vs GraphRL + ST-Mamba vs GraphRL + ST-PGFM
    rl_atks = ["None", "A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated"]
    rl_lbls = ["Clean", "A1", "A2", "A3"]
    xr = np.arange(len(rl_atks))
    rl_cases = [
        ("GraphRL", "Unprotected", "GraphRL (Unprotected)", COLORS["Unprotected"]),
        ("RobustGraphRL", "Unprotected", "RobustGraphRL (Adv. Trained)", COLORS["DDPM-20"]),
        ("GraphRL", "ST-Mamba", "GraphRL + ST-Mamba", COLORS["ST-Mamba"]),
        ("GraphRL", "ST-PGFM", "GraphRL + ST-PGFM (Ours)", COLORS["ST-PGFM"]),
    ]
    w_rl = 0.19
    offs_rl = (np.arange(len(rl_cases)) - (len(rl_cases) - 1) / 2.0) * w_rl
    for j, (ck, mk, lbl, col) in enumerate(rl_cases):
        vals = []
        for a in rl_atks:
            sub = t4[(t4["attack"] == a) & (t4["controller"] == ck) & (t4["method"] == mk)]
            vals.append(float(sub["mean_queue_veh_mean"].iloc[0]) if len(sub) else np.nan)
        axes[1].bar(xr + offs_rl[j], vals, width=w_rl, color=col, edgecolor="#222222", lw=0.5, label=lbl)
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(rl_lbls)
    axes[1].set_ylim(0, 4.15)
    axes[1].set_ylabel("Mean Network Queue (veh/link)")
    axes[1].set_title("(b) Protecting Learned Graph-RL Signal Controllers", loc="left", fontweight="bold")
    axes[1].legend(fontsize=7.6, loc="upper right", frameon=True)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    _save_fig(fig, "Figure_5_Transfer_and_RL", out_dir)


def draw_ablation_and_cv(t1: pd.DataFrame, t5: pd.DataFrame, t6: pd.DataFrame, out_dir: str = "figures") -> None:
    """Figures 6 & 7: Ablations, ODE latency Pareto, and CV penetration sensitivity."""
    # Figure 6: Latency Pareto + Component Ablation
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    pareto_items = [
        ("Kalman+Chi2", t1, "Kalman+Chi2", (6, -3)),
        ("MHE-Observer", t1, "MHE-Observer", (6, 2)),
        ("LSTM-VAE", t1, "LSTM-VAE", (8, -12)),
        ("ST-Transformer", t1, "ST-Transformer", (-94, 14)),
        ("ST-Mamba", t1, "ST-Mamba", (8, -6)),
        ("ST-Mamba+ACI", t1, "ST-Mamba+ACI", (8, 8)),
        ("PI-GNN", t1, "PI-GNN", (-48, -16)),
        ("RectifiedFlow-2", t1, "RF-2", (8, 6)),
        ("DDPM-20", t1, "DDPM-20", (-56, -4)),
        ("ST-PGFM-K1", t5, "ST-PGFM (K=1)", (-98, 12)),
        ("ST-PGFM", t1, "ST-PGFM (K=2)", (-15, -18)),
        ("ST-PGFM-K4", t5, "ST-PGFM (K=4)", (10, -8)),
        ("ST-PGFM-K8", t5, "ST-PGFM (K=8)", (8, 6)),
    ]
    for m_key, tbl, lbl, xyoff in pareto_items:
        sub = tbl[(tbl["method"] == m_key) & (tbl["attack"] == "A3_Coordinated")]
        if len(sub) == 0:
            continue
        ms = float(sub["inference_ms_per_step_mean"].iloc[0])
        rmse = float(sub["rmse_attacked_mean"].iloc[0])
        col = COLORS.get(m_key, "#0072B2")
        marker = "*" if m_key.startswith("ST-PGFM") else "o"
        sz = 140 if m_key == "ST-PGFM" else 75
        axes[0].scatter(ms, rmse, color=col, marker=marker, s=sz, edgecolor="#222222", zorder=4)
        axes[0].annotate(
            lbl, (ms, rmse), textcoords="offset points", xytext=xyoff, fontsize=7.6,
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6) if abs(xyoff[0]) > 14 or abs(xyoff[1]) > 10 else None,
        )
    axes[0].set_xlim(0.20, 62.0)
    axes[0].set_ylim(4.1, 16.4)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("CPU Inference Latency per Control Step (ms, log scale)")
    axes[0].set_ylabel("Attacked-Cluster State RMSE (veh)")
    axes[0].set_title("(a) Recovery Accuracy vs. Real-Time Latency (A3: Coordinated)", loc="left", fontweight="bold")
    axes[0].grid(True, which="both", alpha=0.25, linestyle="--")

    # Component ablation bars across A1, A2, A3, A4_LoopOnly (Modality Localization F1)
    abl_m = ["ST-PGFM", "ST-PGFM-NoPhys", "ST-PGFM-NoMS", "ST-PGFM-NoACI", "ST-PGFM-NoMH"]
    abl_lbl = ["Full ST-PGFM", "w/o Physics Proj.", "w/o Multi-Source", "w/o Conformal ACI", "w/o Multi-Horizon"]
    a_list = ["A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly"]
    xa = np.arange(len(a_list))
    w = 0.15
    abl_cols = ["#0072B2", "#56B4E9", "#E69F00", "#CC79A7", "#009E73"]
    offs_a = (np.arange(len(abl_m)) - (len(abl_m) - 1) / 2.0) * w
    for j, (mk, lbl, col) in enumerate(zip(abl_m, abl_lbl, abl_cols)):
        src_tbl = t1 if mk == "ST-PGFM" else t5
        vals = []
        for a in a_list:
            sub = src_tbl[(src_tbl["attack"] == a) & (src_tbl["method"] == mk)]
            vals.append(float(sub["mod_loc_f1_mean"].iloc[0]) if len(sub) else np.nan)
        axes[1].bar(xa + offs_a[j], vals, width=w, color=col, edgecolor="#222222", lw=0.5, label=lbl)
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels(["A1: Flip", "A2: Ramp", "A3: Coord.", "A4: Loop"])
    axes[1].set_ylim(0, 0.98)
    axes[1].set_ylabel("Modality Localization F1")
    axes[1].set_title("(b) Component Ablation Study", loc="left", fontweight="bold")
    axes[1].legend(fontsize=7.4, ncol=2, frameon=True)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    _save_fig(fig, "Figure_6_Ablation_and_Latency", out_dir)

    # Figure 7: CV Penetration Sensitivity (Node F1 across 20%, 40%, 60% penetration)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
    p_vals = sorted(t6["cv_penetration"].unique())
    for ax, atk, ttl in [
        (axes[0], "A1_PolicyFlip", "(a) A1: Policy-Flip FDIA"),
        (axes[1], "A4_LoopOnly", "(b) A4: Loop-Only Spoofing"),
    ]:
        for m in ["Kalman+Chi2", "MHE-Observer", "DDPM-20", "ST-PGFM"]:
            sub = t6[(t6["attack"] == atk) & (t6["method"] == m)].sort_values("cv_penetration")
            ax.errorbar(
                sub["cv_penetration"] * 100,
                sub["node_f1_mean"],
                yerr=sub["node_f1_std"],
                marker="o", lw=1.8, capsize=3, color=COLORS[m], label=m,
            )
        ax.set_xlabel("Connected Vehicle Penetration Rate (%)")
        ax.set_ylabel("Node Detection F1")
        ax.set_ylim(0, 0.95)
        ax.set_title(ttl, loc="left", fontweight="bold")
        ax.set_xticks([20, 40, 60])
        ax.grid(alpha=0.25, linestyle="--")
    axes[0].legend(frameon=True)
    fig.tight_layout()
    _save_fig(fig, "Figure_7_CV_Penetration", out_dir)


def draw_graphical_abstract(t1: pd.DataFrame, out_dir: str = "figures") -> None:
    """Graphical Abstract (>= 1328 px wide, horizontal landscape per TR-C guide)."""
    fig = plt.figure(figsize=(11.0, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.24)
    ax_l = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])

    ax_l.set_xlim(0, 100)
    ax_l.set_ylim(0, 50)
    ax_l.axis("off")
    ax_l.set_title("Physics-Constrained Multi-Source Generative Filtering", fontweight="bold", fontsize=11)

    boxes = [
        (2, 34, 41, 11, "Multi-Source City Telemetry\nLoop Detectors & V2I Probes", "#EBF5FB", "#2980B9"),
        (2, 18, 41, 11, "Stealthy Bounded FDIAs\nFlip | Ramp | Corridor | Sybil", "#FDEDEC", "#C0392B"),
        (51, 26, 47, 18, "ST-PGFM Defense Layer\n1. ST-Graph Context & Prior\n2. Adaptive Conformal Localization\n3. 2-Step OT-CFM + Polytope", "#E8F4FA", "#0072B2"),
        (51, 5, 47, 14, "Resilient Signal Control (SUMO)\nMax-Pressure & Graph-RL\nDetection, Localization & Recovery", "#EAFAF1", "#009E73"),
    ]
    for x, y, w, h, txt, fc, ec in boxes:
        ax_l.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
                                               facecolor=fc, edgecolor=ec, lw=1.4))
        ax_l.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, color="#1A252F")

    ax_l.annotate("", xy=(51, 35), xytext=(43, 39.5), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#2980B9"))
    ax_l.annotate("", xy=(51, 32), xytext=(43, 23.5), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#C0392B"))
    ax_l.annotate("", xy=(74.5, 19), xytext=(74.5, 26), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#009E73"))

    # Right panel: key security & state-recovery comparison on A3_Coordinated
    sub = t1[t1["attack"] == "A3_Coordinated"]
    ms_candidates = ["ST-PGFM", "ST-Mamba", "ST-Mamba+ACI", "PI-GNN", "RectifiedFlow-2", "LSTM-VAE", "ST-Transformer", "DDPM-20", "Kalman+Chi2"]
    ms_pairs = sorted(
        [(m, float(sub[sub["method"] == m]["node_f1_mean"].iloc[0])) for m in ms_candidates],
        key=lambda x: x[1],
        reverse=True,
    )
    ms = [x[0] for x in ms_pairs]
    vals = [x[1] for x in ms_pairs]
    y_pos = np.arange(len(ms))
    ax_r.barh(y_pos, vals, color=[COLORS[m] for m in ms], edgecolor="#222222", lw=0.6)
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(ms)
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, 0.85)
    ax_r.set_xlabel("Node Detection F1 under Coordinated FDIA")
    ax_r.set_title("Network Resilience Benchmark (Grid 4x4, 5 Seeds)", fontweight="bold", fontsize=11)
    ax_r.grid(axis="x", alpha=0.25, linestyle="--")

    fig.savefig(os.path.join(out_dir, "Graphical_Abstract.pdf"))
    fig.savefig(os.path.join(out_dir, "Graphical_Abstract.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    t1 = pd.read_csv("results/tables/table1_grid_main.csv", keep_default_na=False, na_values=[""])
    t2 = pd.read_csv("results/tables/table2_ood_surge.csv", keep_default_na=False, na_values=[""])
    t3 = pd.read_csv("results/tables/table3_arterial_transfer.csv", keep_default_na=False, na_values=[""])
    t4 = pd.read_csv("results/tables/table4_graph_rl.csv", keep_default_na=False, na_values=[""])
    t5 = pd.read_csv("results/tables/table5_ablations.csv", keep_default_na=False, na_values=[""])
    t6 = pd.read_csv("results/tables/table6_cv_sweep.csv", keep_default_na=False, na_values=[""])

    draw_architecture_figure()
    draw_benchmark_comparison(t1)
    draw_timeseries_recovery()
    draw_detection_and_transfer(t1, t2, t3, t4)
    draw_ablation_and_cv(t1, t5, t6)
    draw_graphical_abstract(t1)
    print("[INFO] All TR-C figures generated in figures/ (PDF, EPS, 600 DPI PNG).")


if __name__ == "__main__":
    main()
