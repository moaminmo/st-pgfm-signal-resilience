"""Spatio-Temporal Physics-Guided Conditional Flow Matching (ST-PGFM).

Core components:
  1. Topology-agnostic Spatio-Temporal Graph Encoder (temporal GRU + directed
     multi-head Graph Attention over road network adjacency).
  2. Physics-Dynamics Prior Head predicting step-ahead queue states from clean
     history, known signal phases, and upstream neighbor discharges.
  3. Optimal-Transport Conditional Flow Matching (OT-CFM) velocity network
     integrating from the dynamics-aligned prior in 1-4 Heun ODE steps.
  4. Modality-aware Adaptive Conformal anomaly localization (loop vs. V2I).
  5. Inference-time data-consistency anchoring (retaining uncompromised streams)
     followed by macroscopic flow-conservation polytope projection.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


Q_SCALE = 30.0


def build_node_history_features(
    q_hist: torch.Tensor,
    occ_hist: torch.Tensor,
    u_hist: torch.Tensor,
    geom: torch.Tensor,
) -> torch.Tensor:
    """Assemble per-node temporal feature tensor [B, W, N, 18].

    Args:
        q_hist: [B, W, N, 4] queue lengths in vehicles.
        occ_hist: [B, W, N, 4] normalized occupancy in [0, 1].
        u_hist: [B, W, N, 2] one-hot active signal phase.
        geom: [B, N, 8] static approach capacities/100 and lanes/3.
    """
    bsz, win, n_nodes, _ = q_hist.shape
    geom_exp = geom.unsqueeze(1).expand(bsz, win, n_nodes, -1)
    return torch.cat([q_hist / Q_SCALE, occ_hist, u_hist, geom_exp], dim=-1)


class DirectedGATLayer(nn.Module):
    """Multi-head directed graph attention layer over intersection adjacency."""

    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hdim = hidden_dim
        self.heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_proj = nn.Linear(6, num_heads)  # [src_q (4), src_phase (2)]
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        adj: torch.Tensor,
        last_q: torch.Tensor,
        last_u: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate upstream neighbor states into target nodes.

        Args:
            h: [B, N, H] temporal node embeddings.
            adj: [N, N] or [B, N, N] directed adjacency (adj[dst, src] = 1).
            last_q: [B, N, 4] normalized previous queue (q_{t-1} / Q_SCALE).
            last_u: [B, N, 2] previous one-hot signal phase u_{t-1}.
        """
        bsz, n_nodes, _ = h.shape
        if adj.dim() == 2:
            adj_b = adj.unsqueeze(0).expand(bsz, -1, -1)
        else:
            adj_b = adj
        eye = torch.eye(n_nodes, device=h.device).unsqueeze(0)
        mask = (adj_b + eye) > 0  # [B, N, N]

        q = self.q_proj(h).view(bsz, n_nodes, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, n_nodes, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, n_nodes, self.heads, self.head_dim).transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Bias attention by source node discharge state [q_{t-1}, u_{t-1}]
        src_state = torch.cat([last_q, last_u], dim=-1)  # [B, N, 6]
        edge_bias = self.edge_proj(src_state).permute(0, 2, 1).unsqueeze(2)  # [B, heads, 1, N]
        attn_logits = attn_logits + edge_bias

        mask_h = mask.unsqueeze(1).expand(-1, self.heads, -1, -1)
        attn_logits = attn_logits.masked_fill(~mask_h, -1e9)
        alpha = torch.softmax(attn_logits, dim=-1)

        agg = torch.matmul(alpha, v).transpose(1, 2).contiguous().view(bsz, n_nodes, self.hdim)
        return self.norm(h + self.out_proj(agg))


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time tau in [0, 1]."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(1000.0), half, device=tau.device)
        )
        args = tau * freqs.view(*([1] * (tau.dim() - 1)), half) * (2.0 * math.pi)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class STPGFM(nn.Module):
    """Spatio-Temporal Physics-Guided Conditional Flow Matching filter."""

    def __init__(
        self,
        hidden_dim: int = 96,
        gat_heads: int = 4,
        prior_sigma: float = 0.35,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.prior_sigma = float(prior_sigma)

        self.in_proj = nn.Sequential(nn.Linear(18, hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gat1 = DirectedGATLayer(hidden_dim, num_heads=gat_heads)
        self.gat2 = DirectedGATLayer(hidden_dim, num_heads=gat_heads)

        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden_dim + 10, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Residual dynamics prior head: predicts delta_q / Q_SCALE from context
        self.prior_head = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

        # Flow matching velocity network v_theta(x_tau, tau, ctx, x_prior)
        self.time_emb = SinusoidalTimeEmbedding(32)
        vf_in = 4 + 4 + 32 + hidden_dim
        self.vf_net = nn.Sequential(
            nn.Linear(vf_in, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

        # Cross-modality sensor expectation head: predicts [occ_loop(4), speed_v2i(4)]
        self.sensor_head = nn.Sequential(
            nn.Linear(4 + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 8),
        )

    def encode_context(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute spatial-temporal context c_t [B, N, H] and dynamics prior x_prior [B, N, 4]."""
        bsz, win, n_nodes, _ = q_hist.shape
        x_hist = build_node_history_features(q_hist, occ_hist, u_hist, geom)
        # Process each node's temporal sequence via GRU
        h_seq = self.in_proj(x_hist).permute(0, 2, 1, 3).reshape(bsz * n_nodes, win, self.hidden_dim)
        _, h_last = self.gru(h_seq)
        h_node = h_last.squeeze(0).view(bsz, n_nodes, self.hidden_dim)

        last_q = q_hist[:, -1] / Q_SCALE
        last_u = u_hist[:, -1]
        h_sp = self.gat1(h_node, adj, last_q, last_u)
        h_sp = self.gat2(h_sp, adj, last_q, last_u)

        ctx = self.ctx_proj(torch.cat([h_sp, geom, last_u], dim=-1))
        delta_prior = self.prior_head(torch.cat([ctx, last_q], dim=-1))
        x_prior = torch.clamp(last_q + delta_prior, min=0.0)
        return ctx, x_prior

    def velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx: torch.Tensor,
        x_prior: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_emb(tau)
        inp = torch.cat([x_tau, x_prior, t_emb, ctx], dim=-1)
        return self.vf_net(inp)

    def compute_training_loss(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
        q_target: torch.Tensor,
        occ_target: torch.Tensor,
        speed_target: torch.Tensor,
        geom_jitter: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """OT-CFM training loss aligned around the dynamics prior."""
        if geom_jitter > 0.0 and self.training:
            geom_in = torch.clamp(geom * (1.0 + geom_jitter * torch.randn_like(geom)), min=0.05)
        else:
            geom_in = geom
        ctx, x_prior = self.encode_context(q_hist, occ_hist, u_hist, geom_in, adj)
        x_1 = q_target / Q_SCALE

        # Dynamics prior loss
        loss_prior = F.smooth_l1_loss(x_prior, x_1, beta=0.05)

        # Conditional Flow Matching from prior-centered Gaussian x_0
        eps = torch.randn_like(x_1) * (self.prior_sigma / Q_SCALE * 3.0)
        x_0 = torch.clamp(x_prior.detach() + eps, min=0.0)
        tau = torch.rand(x_1.shape[0], x_1.shape[1], 1, device=x_1.device)
        x_tau = (1.0 - tau) * x_0 + tau * x_1
        target_vel = x_1 - x_0
        pred_vel = self.velocity(x_tau, tau, ctx, x_prior.detach())
        loss_cfm = F.mse_loss(pred_vel, target_vel)

        # Multi-source auxiliary consistency loss
        ms_pred = self.sensor_head(torch.cat([x_1, ctx], dim=-1))
        occ_pred = torch.sigmoid(ms_pred[..., :4])
        spd_pred = torch.sigmoid(ms_pred[..., 4:])
        loss_ms = F.mse_loss(occ_pred, occ_target) + F.mse_loss(spd_pred, speed_target)

        loss = loss_prior + loss_cfm + 0.25 * loss_ms
        logs = {
            "loss": float(loss.item()),
            "prior": float(loss_prior.item()),
            "cfm": float(loss_cfm.item()),
            "ms": float(loss_ms.item()),
        }
        return loss, logs

    def compute_rollout_loss(
        self,
        q_seq: torch.Tensor,
        occ_seq: torch.Tensor,
        u_seq: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
        win: int = 8,
        rollout_steps: int = 4,
        caps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Multi-step autoregressive prior consistency loss to prevent open-loop drift."""
        q_buf = q_seq[:, :win].clone()
        occ_buf = occ_seq[:, :win].clone()
        total_loss = torch.zeros((), device=q_seq.device)
        cap_denom = torch.clamp(caps, min=1.0) if caps is not None else 60.0
        for k in range(rollout_steps):
            u_win = u_seq[:, k : k + win]
            _, x_prior = self.encode_context(q_buf, occ_buf, u_win, geom, adj)
            q_target = q_seq[:, win + k]
            total_loss = total_loss + F.smooth_l1_loss(x_prior, q_target / Q_SCALE, beta=0.05)
            # Feed predicted prior back into buffer normalized by true approach capacity
            q_pred = torch.clamp(x_prior * Q_SCALE, min=0.0)
            occ_pred = torch.clamp(q_pred / cap_denom, 0.0, 1.0)
            q_buf = torch.cat([q_buf[:, 1:], q_pred.unsqueeze(1)], dim=1)
            occ_buf = torch.cat([occ_buf[:, 1:], occ_pred.unsqueeze(1)], dim=1)
        return total_loss / float(rollout_steps)

    @torch.no_grad()
    def sample_flow(
        self,
        ctx: torch.Tensor,
        x_prior: torch.Tensor,
        n_steps: int = 2,
        anchor_obs: Optional[torch.Tensor] = None,
        anchor_mask: Optional[torch.Tensor] = None,
        anchor_weight: float = 0.65,
    ) -> torch.Tensor:
        """Integrate learned ODE with Heun's method and optional uncompromised data consistency."""
        x = x_prior.clone()
        dt = 1.0 / float(n_steps)
        bsz, n_nodes, _ = x.shape

        for s in range(n_steps):
            t0 = torch.full((bsz, n_nodes, 1), s * dt, device=x.device)
            v1 = self.velocity(x, t0, ctx, x_prior)
            if n_steps >= 2:
                x_euler = x + dt * v1
                t1 = torch.full((bsz, n_nodes, 1), (s + 1) * dt, device=x.device)
                v2 = self.velocity(x_euler, t1, ctx, x_prior)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1

            # Data-consistency blending on uncompromised modality coordinates
            if anchor_obs is not None and anchor_mask is not None:
                tau_next = (s + 1) * dt
                target_t = (1.0 - tau_next) * x_prior + tau_next * anchor_obs
                blend = anchor_weight * tau_next
                x = torch.where(anchor_mask > 0.5, (1.0 - blend) * x + blend * target_t, x)

        return torch.clamp(x, min=0.0)

    @torch.no_grad()
    def predict_state_and_scores(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
        y_loop: torch.Tensor,
        occ_loop: torch.Tensor,
        y_v2i: torch.Tensor,
        speed_v2i: torch.Tensor,
        caps: torch.Tensor,
        n_steps: int = 2,
        cv_penetration: float = 0.40,
    ) -> Dict[str, torch.Tensor]:
        """Run one online step: predict clean distribution and compute per-node modality scores."""
        ctx, x_prior = self.encode_context(q_hist, occ_hist, u_hist, geom, adj)
        x_fm = self.sample_flow(ctx, x_prior, n_steps=n_steps)
        q_fm = torch.clamp(x_fm * Q_SCALE, min=torch.zeros_like(caps), max=caps)

        ms_pred = self.sensor_head(torch.cat([x_fm, ctx], dim=-1))
        occ_pred = torch.sigmoid(ms_pred[..., :4])
        spd_pred = torch.sigmoid(ms_pred[..., 4:])

        # Heteroscedastic per-node modality nonconformity scores [B, N]
        # Normalized strictly by physics-predicted scale q_fm (not observed y) so
        # inflated adversarial reports cannot enlarge the denominator to mask attacks.
        scale_l = torch.clamp(q_fm, min=2.5)
        q_loop_norm_err = ((y_loop - q_fm) ** 2) / scale_l
        # Combine mean and peak approach deviation to catch localized 1- or 2-lane spoofing
        q_loop_stat = 0.5 * q_loop_norm_err.mean(dim=-1) + 0.5 * q_loop_norm_err.max(dim=-1).values
        occ_sq = (occ_loop - occ_pred) ** 2
        occ_stat = 0.5 * occ_sq.mean(dim=-1) + 0.5 * occ_sq.max(dim=-1).values
        score_loop = torch.sqrt(q_loop_stat + 15.0 * occ_stat + 1e-6)

        # 2. V2I stream normalized by expected binomial sampling variance from q_fm
        var_cv = torch.clamp(q_fm, min=3.0) * (1.0 - cv_penetration) / max(cv_penetration, 0.05) + 2.0
        q_v2i_err = ((y_v2i - q_fm) ** 2) / var_cv
        q_v2i_stat = 0.5 * q_v2i_err.mean(dim=-1) + 0.5 * q_v2i_err.max(dim=-1).values
        spd_sq = (speed_v2i - spd_pred) ** 2
        spd_stat = 0.5 * spd_sq.mean(dim=-1) + 0.5 * spd_sq.max(dim=-1).values
        score_v2i = torch.sqrt(q_v2i_stat + 12.0 * spd_stat + 1e-6)

        # 3. Cross-modality divergence (direct physical consistency between Loop and V2I)
        cross_err = ((y_loop - y_v2i) ** 2) / (var_cv + 1.0)
        score_cross = torch.sqrt(0.5 * cross_err.mean(dim=-1) + 0.5 * cross_err.max(dim=-1).values + 1e-6)

        # 4. Signed N-S vs E-W phase-pressure loop innovation (detects subtle A1 policy flips)
        p_loop = (y_loop[..., 0] + y_loop[..., 2]) - (y_loop[..., 1] + y_loop[..., 3])
        p_fm = (q_fm[..., 0] + q_fm[..., 2]) - (q_fm[..., 1] + q_fm[..., 3])
        p_scale = torch.sqrt(2.0 * torch.clamp(q_fm, min=2.5).sum(dim=-1))
        signed_press = (p_loop - p_fm) / p_scale

        return {
            "ctx": ctx,
            "x_prior": x_prior,
            "q_fm": q_fm,
            "occ_pred": occ_pred,
            "spd_pred": spd_pred,
            "score_loop": score_loop,
            "score_v2i": score_v2i,
            "score_cross": score_cross,
            "signed_press": signed_press,
            "spd_stat": spd_stat,
        }

    @torch.no_grad()
    def predict_horizon_score(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_seq: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
        y_loop: torch.Tensor,
        occ_loop: torch.Tensor,
        caps: torch.Tensor,
        k_roll: int = 5,
        n_steps: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll dynamics open-loop for k_roll steps to expose slow-ramp drift.

        Args:
            q_hist: [B, W, N, 4] trusted queue window ending at t - k_roll.
            occ_hist: [B, W, N, 4] trusted occupancy window ending at t - k_roll.
            u_seq: [B, W + k_roll - 1, N, 2] applied signal phases from t - k_roll - W + 1 through t - 1.
        """
        win = q_hist.shape[1]
        qb = q_hist.clone()
        ob = occ_hist.clone()
        z_caps = torch.zeros_like(caps)
        for k in range(k_roll):
            uk = u_seq[:, k : k + win]
            ctx, xp = self.encode_context(qb, ob, uk, geom, adj)
            if k == k_roll - 1:
                xfm = self.sample_flow(ctx, xp, n_steps=n_steps)
                qp = torch.clamp(xfm * Q_SCALE, min=z_caps, max=caps)
                op = torch.sigmoid(self.sensor_head(torch.cat([xfm, ctx], dim=-1))[..., :4])
            else:
                qp = torch.clamp(xp * Q_SCALE, min=z_caps, max=caps)
                op = torch.sigmoid(self.sensor_head(torch.cat([xp, ctx], dim=-1))[..., :4])
            qb = torch.cat([qb[:, 1:], qp.unsqueeze(1)], dim=1)
            ob = torch.cat([ob[:, 1:], op.unsqueeze(1)], dim=1)

        rq = ((y_loop - qp) ** 2) / torch.clamp(qp, min=2.5)
        ro = (occ_loop - op) ** 2
        s_roll = torch.sqrt(
            0.5 * rq.mean(dim=-1)
            + 0.5 * rq.max(dim=-1).values
            + 15.0 * (0.5 * ro.mean(dim=-1) + 0.5 * ro.max(dim=-1).values)
            + 1e-6
        )
        return qp, op, s_roll


def project_flow_conservation(
    q_cand: np.ndarray,
    q_prev: np.ndarray,
    u_prev: np.ndarray,
    caps: np.ndarray,
    upstream_node: np.ndarray,
    max_depart_green: float = 9.0,
    max_arrival_step: float = 4.5,
    edge_lanes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project recovered queue estimates onto macroscopic flow-conservation bounds.

    Enforces:
      - Capacity bounds: 0 <= q <= Q_max
      - Red-phase non-depletion: vehicles on red lanes cannot vanish without green.
      - Green-phase bounded discharge scaled by lane count and upstream/exogenous inflow.
    """
    n_nodes = q_cand.shape[0]
    q_out = np.clip(q_cand, 0.0, caps).astype(np.float32)

    for i in range(n_nodes):
        active_ns = int(u_prev[i]) == 0
        for d in range(4):
            is_green = (d in (0, 2)) if active_ns else (d in (1, 3))
            lanes_d = float(edge_lanes[i, d]) if edge_lanes is not None else 2.0
            dep_bound = max_depart_green * (lanes_d / 2.0)
            arr_bound = max_arrival_step * (lanes_d / 2.0)
            up_idx = int(upstream_node[i, d])
            up_inflow = 2.0 * (lanes_d / 2.0) if up_idx >= 0 else 0.0

            q_min = max(0.0, float(q_prev[i, d]) - (dep_bound if is_green else 0.75))
            q_max = min(float(caps[i, d]), float(q_prev[i, d]) + arr_bound + up_inflow)
            q_out[i, d] = float(np.clip(q_out[i, d], q_min, max(q_min, q_max)))
    return q_out


class STPGFMDefender:
    """Closed-loop online wrapper for ST-PGFM with Adaptive Conformal Localization."""

    def __init__(
        self,
        model: STPGFM,
        topo,
        tau_loop: float,
        tau_v2i: float,
        tau_cross: float,
        tau_roll: float = 4.85,
        tau_press: float = 1.25,
        k_roll: int = 4,
        n_steps: int = 2,
        cv_penetration: float = 0.40,
        alpha_target: float = 0.05,
        use_physics_proj: bool = True,
        use_multisource: bool = True,
        use_conformal: bool = True,
        use_multihorizon: bool = True,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.topo = topo
        self.tau_loop_base = float(tau_loop)
        self.tau_v2i_base = float(tau_v2i)
        self.tau_cross_base = float(tau_cross)
        self.tau_roll_base = float(tau_roll)
        self.tau_press_base = float(tau_press)
        self.k_roll = int(k_roll)
        self.n_steps = int(n_steps)
        self.cv_penetration = float(cv_penetration)
        self.alpha_target = float(alpha_target)
        self.use_physics_proj = bool(use_physics_proj)
        self.use_multisource = bool(use_multisource)
        self.use_conformal = bool(use_conformal)
        self.use_multihorizon = bool(use_multihorizon)
        self.device = device

        self.n_nodes = len(topo.tls_ids)
        self.win = 8
        self.adj_t = torch.tensor(topo.adj_matrix, dtype=torch.float32, device=device)
        caps_norm = (topo.edge_capacities / 100.0).astype(np.float32)
        lanes_norm = (topo.edge_lanes / 3.0).astype(np.float32)
        self.geom_t = torch.tensor(
            np.concatenate([caps_norm, lanes_norm], axis=-1),
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        self.caps_np = topo.edge_capacities.astype(np.float32)
        self.lanes_np = topo.edge_lanes.astype(np.float32)
        self.caps_t = torch.tensor(self.caps_np, dtype=torch.float32, device=device).unsqueeze(0)

        self.q_buf: list[np.ndarray] = []
        self.occ_buf: list[np.ndarray] = []
        self.q_raw_buf: list[np.ndarray] = []
        self.occ_raw_buf: list[np.ndarray] = []
        self.u_buf: list[np.ndarray] = []
        # Smoothed score & CUSUM accumulators to catch slow-ramp and policy-flip attacks
        self.ema_loop = np.zeros(self.n_nodes, dtype=np.float32)
        self.ema_v2i = np.zeros(self.n_nodes, dtype=np.float32)
        self.ema_signed_press = np.zeros(self.n_nodes, dtype=np.float32)
        self.cusum_loop = np.zeros(self.n_nodes, dtype=np.float32)
        self.cusum_v2i = np.zeros(self.n_nodes, dtype=np.float32)
        # Adaptive conformal multiplier & post-attack restorative resynchronization state
        self.aci_scale = np.ones(self.n_nodes, dtype=np.float32)
        self.blind_streak = np.zeros(self.n_nodes, dtype=np.int64)
        self.cum_bias = np.zeros((self.n_nodes, 4), dtype=np.float32)
        self.restore_streak = np.zeros(self.n_nodes, dtype=np.int64)
        self.restore_armed = np.zeros(self.n_nodes, dtype=bool)

    def reset(self) -> None:
        self.q_buf.clear()
        self.occ_buf.clear()
        self.q_raw_buf.clear()
        self.occ_raw_buf.clear()
        self.u_buf.clear()
        self.ema_loop.fill(0.0)
        self.ema_v2i.fill(0.0)
        self.ema_signed_press.fill(0.0)
        self.cusum_loop.fill(0.0)
        self.cusum_v2i.fill(0.0)
        self.aci_scale.fill(1.0)
        self.blind_streak.fill(0)
        self.cum_bias.fill(0.0)
        self.restore_streak.fill(0)
        self.restore_armed.fill(False)

    def _build_hist_from(
        self,
        q_seq: list[np.ndarray],
        occ_seq: list[np.ndarray],
        u_cur: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Pad left with earliest observation during initial warm-up steps
        q_list = list(q_seq[-self.win :])
        occ_list = list(occ_seq[-self.win :])
        # u_hist[:, -1] must equal u_{t-1} (prev_action driving transition t-1 -> t)
        u_list = list(self.u_buf[-(self.win - 1) :]) + [u_cur] if self.win > 1 else [u_cur]
        while len(q_list) < self.win:
            q_list.insert(0, q_list[0])
            occ_list.insert(0, occ_list[0])
        while len(u_list) < self.win:
            u_list.insert(0, u_list[0])

        q_arr = np.stack(q_list[-self.win :], axis=0)
        occ_arr = np.stack(occ_list[-self.win :], axis=0)
        u_arr = np.stack(u_list[-self.win :], axis=0)

        q_t = torch.tensor(q_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
        occ_t = torch.tensor(occ_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
        u_t = torch.tensor(u_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
        return q_t, occ_t, u_t

    @torch.no_grad()
    def step(
        self,
        obs: Dict[str, np.ndarray],
        prev_action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter incoming multi-source observations and localize anomalies.

        Returns:
            q_safe: [N, 4] trusted or recovered queue estimates.
            node_flag: [N] binary anomaly alert per intersection.
            mod_flag: [N, 2] binary anomaly localization [loop_flag, v2i_flag].
        """
        y_loop = obs["y_loop"].astype(np.float32)
        occ_loop = obs["occ_loop"].astype(np.float32)
        y_v2i = obs["y_v2i"].astype(np.float32)
        speed_v2i = obs["speed_v2i"].astype(np.float32)

        u_oh = np.zeros((self.n_nodes, 2), dtype=np.float32)
        u_oh[np.arange(self.n_nodes), prev_action] = 1.0

        # Warm-up first 2 steps using inverse-variance clean fusion
        if len(self.q_buf) < 2:
            q_init = 0.8 * y_loop + 0.2 * y_v2i if self.use_multisource else y_loop.copy()
            self.q_buf.append(q_init.copy())
            self.occ_buf.append(occ_loop.copy())
            self.q_raw_buf.append(y_loop.copy())
            self.occ_raw_buf.append(occ_loop.copy())
            if len(self.q_buf) > 1:
                self.u_buf.append(u_oh)
            return q_init, np.zeros(self.n_nodes, dtype=np.int64), np.zeros((self.n_nodes, 2), dtype=np.int64)

        q_hist_t, occ_hist_t, u_hist_t = self._build_hist_from(self.q_buf, self.occ_buf, u_oh)
        y_loop_t = torch.tensor(y_loop, dtype=torch.float32, device=self.device).unsqueeze(0)
        occ_loop_t = torch.tensor(occ_loop, dtype=torch.float32, device=self.device).unsqueeze(0)
        y_v2i_t = torch.tensor(y_v2i, dtype=torch.float32, device=self.device).unsqueeze(0)
        spd_v2i_t = torch.tensor(speed_v2i, dtype=torch.float32, device=self.device).unsqueeze(0)

        pred = self.model.predict_state_and_scores(
            q_hist_t,
            occ_hist_t,
            u_hist_t,
            self.geom_t,
            self.adj_t,
            y_loop_t,
            occ_loop_t,
            y_v2i_t,
            spd_v2i_t,
            self.caps_t,
            n_steps=self.n_steps,
            cv_penetration=self.cv_penetration,
        )

        q_fm = pred["q_fm"].squeeze(0).cpu().numpy()
        occ_pred = pred["occ_pred"].squeeze(0).cpu().numpy()
        s_loop = pred["score_loop"].squeeze(0).cpu().numpy()
        s_v2i = pred["score_v2i"].squeeze(0).cpu().numpy()
        s_cross = pred["score_cross"].squeeze(0).cpu().numpy()
        signed_press_cur = pred["signed_press"].squeeze(0).cpu().numpy()
        spd_stat_cur = pred["spd_stat"].squeeze(0).cpu().numpy()

        scale = self.aci_scale if self.use_conformal else np.ones(self.n_nodes, dtype=np.float32)
        thr_l = self.tau_loop_base * scale
        thr_v = self.tau_v2i_base * scale
        thr_c = self.tau_cross_base * scale
        thr_p = self.tau_press_base * scale

        # Restorative innovation-triggered resynchronization:
        # Prevents permanent open-loop lockout on high-demand or heterogeneous intersections
        # once an adversarial perturbation withdraws and physical 1-step dynamics hold.
        if np.any(self.blind_streak >= 4):
            qr_t, or_t, _ = self._build_hist_from(self.q_raw_buf, self.occ_raw_buf, u_oh)
            pred_raw = self.model.predict_state_and_scores(
                qr_t,
                or_t,
                u_hist_t,
                self.geom_t,
                self.adj_t,
                y_loop_t,
                occ_loop_t,
                y_v2i_t,
                spd_v2i_t,
                self.caps_t,
                n_steps=self.n_steps,
                cv_penetration=self.cv_penetration,
            )
            q_fm_raw = pred_raw["q_fm"].squeeze(0).cpu().numpy()
            s_loop_raw = pred_raw["score_loop"].squeeze(0).cpu().numpy()
            s_v2i_raw = pred_raw["score_v2i"].squeeze(0).cpu().numpy()
            sp_raw = pred_raw["signed_press"].squeeze(0).cpu().numpy()
            w_tail = min(len(self.q_buf), self.win)
            s_roll_raw = None
            if self.use_multihorizon and len(self.q_raw_buf) >= self.k_roll + 2:
                # Only compute 4-step raw rollout if any locked node passes 1-step & cross agreement
                need_raw_roll = any(
                    (self.blind_streak[i] >= 4)
                    and (not self.restore_armed[i])
                    and (s_loop_raw[i] < 0.85 * thr_l[i])
                    and ((not self.use_multisource) or (s_cross[i] < 0.72 * thr_c[i]))
                    for i in range(self.n_nodes)
                )
                if need_raw_roll:
                    qr_e = len(self.q_raw_buf) - self.k_roll + 1
                    qrr = list(self.q_raw_buf[max(0, qr_e - self.win) : qr_e])
                    orr = list(self.occ_raw_buf[max(0, qr_e - self.win) : qr_e])
                    while len(qrr) < self.win:
                        qrr.insert(0, qrr[0])
                        orr.insert(0, orr[0])
                    u_need_r = self.win + self.k_roll - 1
                    u_all_r = list(self.u_buf) + [u_oh]
                    urr = u_all_r[max(0, len(u_all_r) - u_need_r) :]
                    while len(urr) < u_need_r:
                        urr.insert(0, urr[0])
                    qh_rr = torch.tensor(np.stack(qrr[-self.win :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0)
                    oh_rr = torch.tensor(np.stack(orr[-self.win :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0)
                    uh_rr = torch.tensor(np.stack(urr[-u_need_r :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0)
                    _, _, sr_raw_t = self.model.predict_horizon_score(
                        qh_rr, oh_rr, uh_rr, self.geom_t, self.adj_t, y_loop_t, occ_loop_t, self.caps_t,
                        k_roll=self.k_roll, n_steps=self.n_steps,
                    )
                    s_roll_raw = sr_raw_t.squeeze(0).cpu().numpy()

            thr_r_cur = self.tau_roll_base * scale
            for i in range(self.n_nodes):
                if self.blind_streak[i] >= 4:
                    bias_l1 = float(np.sum(np.abs(self.cum_bias[i])))
                    bias_dir = np.sign(self.cum_bias[i])
                    raw_innov = y_loop[i] - q_fm_raw[i]
                    oppose = float(np.sum(raw_innov * bias_dir))
                    clean_consensus = (
                        s_roll_raw is not None
                        and (s_roll_raw[i] < 0.85 * thr_r_cur[i])
                        and (s_loop_raw[i] < 0.78 * thr_l[i])
                        and ((not self.use_multisource) or (s_cross[i] < 0.72 * thr_c[i] and s_v2i_raw[i] < 0.85 * thr_v[i]))
                        and spd_stat_cur[i] < 0.08
                    )
                    if oppose < -max(5.0, 0.40 * bias_l1) or clean_consensus:
                        self.restore_armed[i] = True
                        self.restore_streak[i] = 1 if clean_consensus else 0
                    elif self.restore_armed[i]:
                        v2i_ok = (not self.use_multisource) or (s_v2i_raw[i] < 0.85 * thr_v[i])
                        if s_loop_raw[i] < 0.78 * thr_l[i] and v2i_ok:
                            self.restore_streak[i] += 1
                        else:
                            self.restore_streak[i] = 0
                        if self.restore_streak[i] >= 2:
                            q_fm[i] = y_loop[i]
                            occ_pred[i] = occ_loop[i]
                            for k in range(1, w_tail + 1):
                                self.q_buf[-k][i] = self.q_raw_buf[-k][i]
                                self.occ_buf[-k][i] = self.occ_raw_buf[-k][i]
                            s_loop[i] = s_loop_raw[i]
                            s_v2i[i] = s_v2i_raw[i]
                            signed_press_cur[i] = sp_raw[i]
                            self.ema_loop[i] = s_loop_raw[i]
                            self.ema_v2i[i] = s_v2i_raw[i]
                            self.ema_signed_press[i] = sp_raw[i]
                            self.cusum_loop[i] = 0.0
                            self.cusum_v2i[i] = 0.0
                            self.blind_streak[i] = 0
                            self.cum_bias[i] = 0.0
                            self.restore_armed[i] = False
                            self.restore_streak[i] = 0

        self.ema_loop = 0.78 * s_loop + 0.22 * self.ema_loop
        self.ema_v2i = 0.65 * s_v2i + 0.35 * self.ema_v2i
        self.ema_signed_press = 0.55 * signed_press_cur + 0.45 * self.ema_signed_press
        s_press = np.abs(self.ema_signed_press)

        # Calibrated CUSUM tracks sustained low-amplitude bias while gently forgetting single spikes
        self.cusum_loop = np.maximum(0.0, self.cusum_loop + (s_loop - 0.72 * thr_l))
        self.cusum_v2i = np.maximum(0.0, self.cusum_v2i + (s_v2i - 0.75 * thr_v))
        self.cusum_loop = np.where(s_loop < 0.72 * thr_l, self.cusum_loop * 0.65, self.cusum_loop)
        self.cusum_v2i = np.where(s_v2i < 0.75 * thr_v, self.cusum_v2i * 0.65, self.cusum_v2i)

        loop_flag = (
            (self.ema_loop > thr_l)
            | (s_loop > 1.05 * thr_l)
            | (self.cusum_loop > 1.35 * thr_l)
            | (s_press > thr_p)
        ).astype(np.int64)
        v2i_flag = ((self.ema_v2i > thr_v) | (self.cusum_v2i > 1.40 * thr_v)).astype(np.int64)

        # Multi-horizon open-loop conformal safeguard:
        # Evaluates k_roll steps forward from t - k_roll without recent sensor feedback
        # to catch stealthy bounded ramps (+0.65..+3.0 veh/step) before they boil q_buf.
        if self.use_multihorizon and np.any(loop_flag == 0) and len(self.q_buf) >= self.k_roll + 2:
            q_end = len(self.q_buf) - self.k_roll + 1
            qr_list = list(self.q_buf[max(0, q_end - self.win) : q_end])
            or_list = list(self.occ_buf[max(0, q_end - self.win) : q_end])
            while len(qr_list) < self.win:
                qr_list.insert(0, qr_list[0])
                or_list.insert(0, or_list[0])
            u_need = self.win + self.k_roll - 1
            u_all = list(self.u_buf) + [u_oh]
            ur_list = u_all[max(0, len(u_all) - u_need) :]
            while len(ur_list) < u_need:
                ur_list.insert(0, ur_list[0])

            qh_mh = torch.tensor(np.stack(qr_list[-self.win :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0)
            oh_mh = torch.tensor(np.stack(or_list[-self.win :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0)
            uh_mh = torch.tensor(np.stack(ur_list[-u_need :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0)
            qp_mh, op_mh, s_roll_t = self.model.predict_horizon_score(
                qh_mh, oh_mh, uh_mh, self.geom_t, self.adj_t, y_loop_t, occ_loop_t, self.caps_t,
                k_roll=self.k_roll, n_steps=self.n_steps,
            )
            s_roll = s_roll_t.squeeze(0).cpu().numpy()
            thr_r = self.tau_roll_base * scale
            hit_r = (s_roll > thr_r) & (loop_flag == 0)
            if np.any(hit_r):
                qp_mh_np = qp_mh.squeeze(0).cpu().numpy()
                op_mh_np = op_mh.squeeze(0).cpu().numpy()
                for i in np.where(hit_r)[0]:
                    loop_flag[i] = 1
                    q_fm[i] = qp_mh_np[i]
                    occ_pred[i] = op_mh_np[i]
                    s_loop[i] = max(s_loop[i], 1.20 * thr_l[i])

        if not self.use_multisource:
            v2i_flag[:] = 1
            cross_flag = np.zeros(self.n_nodes, dtype=np.int64)
        else:
            cross_flag = (s_cross > thr_c).astype(np.int64)

        # Cross-modality arbitration & Byzantine corroboration check:
        if self.use_multisource:
            for i in range(self.n_nodes):
                rl = max(s_loop[i], self.ema_loop[i], s_press[i] / max(thr_p[i], 1e-6) * thr_l[i]) / max(thr_l[i], 1e-6)
                rv = max(s_v2i[i], self.ema_v2i[i]) / max(thr_v[i], 1e-6)
                rc = s_cross[i] / max(thr_c[i], 1e-6)
                if cross_flag[i] == 1:
                    if loop_flag[i] == 0 and v2i_flag[i] == 0 and (max(rl, rv) > 0.52 or spd_stat_cur[i] > 0.12 or rc > 1.15):
                        rl_ev = rl + 2.0 * float(np.mean((occ_loop[i] - occ_pred[i]) ** 2))
                        rv_ev = rv + 1.5 * float(spd_stat_cur[i])
                        if rl_ev >= rv_ev:
                            loop_flag[i] = 1
                        else:
                            v2i_flag[i] = 1
                    elif loop_flag[i] == 1 and v2i_flag[i] == 1:
                        if rl > 1.6 * rv and rv < 1.30:
                            v2i_flag[i] = 0
                        elif rv > 1.6 * rl and rl < 1.30:
                            loop_flag[i] = 0
                else:
                    # If Loop violates physics or signed phase pressure yet V2I tracks Loop,
                    # classify V2I as jointly compromised to forbid corrupt data-consistency anchoring.
                    if loop_flag[i] == 1 and v2i_flag[i] == 0 and rc < 0.72 and ((rl > 1.15 and rv > 0.55) or spd_stat_cur[i] > 0.08):
                        v2i_flag[i] = 1

        self.cusum_loop = np.minimum(self.cusum_loop, 2.2 * thr_l)
        self.cusum_v2i = np.minimum(self.cusum_v2i, 2.2 * thr_v)

        node_flag = np.maximum(loop_flag, v2i_flag) if self.use_multisource else loop_flag.copy()
        mod_flag = np.stack([loop_flag, v2i_flag], axis=-1)

        for i in range(self.n_nodes):
            if loop_flag[i] == 1:
                self.blind_streak[i] += 1
                self.cum_bias[i] = 0.85 * self.cum_bias[i] + 0.15 * (y_loop[i] - q_fm[i])
            else:
                self.blind_streak[i] = 0
                self.cum_bias[i] = 0.0
                self.restore_armed[i] = False
                self.restore_streak[i] = 0

        # Modality-aware data-consistency re-integration when one modality is clean
        q_safe = q_fm.copy()
        if self.use_multisource:
            anchor_obs = np.zeros_like(q_fm)
            anchor_mask = np.zeros_like(q_fm)
            need_dc = False
            for i in range(self.n_nodes):
                if loop_flag[i] == 1 and v2i_flag[i] == 0:
                    if s_cross[i] > 0.50 * thr_c[i]:
                        anchor_obs[i] = y_v2i[i] / Q_SCALE
                        anchor_mask[i] = 1.0
                        need_dc = True
                elif v2i_flag[i] == 1 and loop_flag[i] == 0:
                    # Loop is verified clean (2-of-3 consensus with dynamics): trust Loop directly!
                    q_safe[i] = 0.85 * y_loop[i] + 0.15 * q_fm[i]
            if need_dc:
                a_obs_t = torch.tensor(anchor_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                a_msk_t = torch.tensor(anchor_mask, dtype=torch.float32, device=self.device).unsqueeze(0)
                x_dc = self.model.sample_flow(
                    pred["ctx"],
                    pred["x_prior"],
                    n_steps=self.n_steps,
                    anchor_obs=a_obs_t,
                    anchor_mask=a_msk_t,
                    anchor_weight=0.75,
                )
                q_dc = np.clip(x_dc.squeeze(0).cpu().numpy() * Q_SCALE, 0.0, self.caps_np)
                for i in range(self.n_nodes):
                    if anchor_mask[i].sum() > 0:
                        q_safe[i] = q_dc[i]

        # Normal nodes fuse clean sensors with generative prior; only Loop+V2I compromised use pure q_fm
        for i in range(self.n_nodes):
            if node_flag[i] == 0:
                if self.use_multisource:
                    q_safe[i] = 0.78 * y_loop[i] + 0.12 * y_v2i[i] + 0.10 * q_fm[i]
                else:
                    q_safe[i] = 0.88 * y_loop[i] + 0.12 * q_fm[i]

        # Hard macroscopic flow-conservation projection ONLY when recovering compromised Loop
        if self.use_physics_proj:
            for i in range(self.n_nodes):
                if loop_flag[i] == 1:
                    q_safe[i : i + 1] = project_flow_conservation(
                        q_safe[i : i + 1],
                        self.q_buf[-1][i : i + 1],
                        prev_action[i : i + 1],
                        self.caps_np[i : i + 1],
                        self.topo.upstream_node[i : i + 1],
                        edge_lanes=self.lanes_np[i : i + 1],
                    )

        # Adaptive Conformal Inference (ACI) multiplier update for shift robustness
        if self.use_conformal:
            alpha_eff = min(self.alpha_target * 0.5, 0.025)
            err_ind = node_flag.astype(np.float32) - alpha_eff
            self.aci_scale = np.clip(self.aci_scale * np.exp(0.038 * err_ind), 0.90, 2.10)

        occ_next = np.where((loop_flag == 1)[:, None], occ_pred, occ_loop)
        self.q_buf.append(q_safe.copy())
        self.occ_buf.append(occ_next.astype(np.float32))
        self.q_raw_buf.append(y_loop.copy())
        self.occ_raw_buf.append(occ_loop.copy())
        self.u_buf.append(u_oh)
        return q_safe, node_flag, mod_flag
