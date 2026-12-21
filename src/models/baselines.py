"""Control-theoretic, classical ML, and modern deep generative baselines.

All online wrappers expose a uniform ``step(obs, prev_action)`` interface
returning ``(q_safe, node_flag, mod_flag)`` for fair closed-loop SUMO evaluation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest

from src.models.st_pgfm import (
    DirectedGATLayer,
    Q_SCALE,
    SinusoidalTimeEmbedding,
    build_node_history_features,
    project_flow_conservation,
)


# =====================================================================
# 1. Control-Theoretic Baselines: Kalman + Chi2 & Moving-Horizon (MHE)
# =====================================================================

class KalmanChi2Defender:
    """Linear flow-conservation Kalman observer with chi-square innovation test."""

    def __init__(
        self,
        topo,
        tau_chi2: float = 9.0,
        process_var: float = 1.2,
        meas_var: float = 0.35,
    ) -> None:
        self.topo = topo
        self.n_nodes = len(topo.tls_ids)
        self.tau_chi2 = float(tau_chi2)
        self.Q = float(process_var)
        self.R = float(meas_var)

        self.x_hat = np.zeros((self.n_nodes, 4), dtype=np.float32)
        self.P = np.ones((self.n_nodes, 4), dtype=np.float32)
        self.initialized = False

    def reset(self) -> None:
        self.x_hat.fill(0.0)
        self.P.fill(1.0)
        self.initialized = False

    def step(
        self,
        obs: Dict[str, np.ndarray],
        prev_action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = 0.8 * obs["y_loop"] + 0.2 * obs["y_v2i"]
        caps = self.topo.edge_capacities
        if not self.initialized:
            self.x_hat = y.copy()
            self.initialized = True
            return self.x_hat.copy(), np.zeros(self.n_nodes, dtype=np.int64), np.zeros((self.n_nodes, 2), dtype=np.int64)

        # Predict step using macroscopic arrival/departure model
        x_pred = self.x_hat.copy()
        for i in range(self.n_nodes):
            ns_green = int(prev_action[i]) == 0
            for d in range(4):
                is_green = (d in (0, 2)) if ns_green else (d in (1, 3))
                # Approximate net drift: ~0.6 arrival minus ~2.5 departure when green
                drift = -1.8 if (is_green and x_pred[i, d] > 1.5) else 0.5
                x_pred[i, d] = float(np.clip(x_pred[i, d] + drift, 0.0, caps[i, d]))
        P_pred = self.P + self.Q

        # Innovation & chi-square test per node
        innov = y - x_pred
        S = P_pred + self.R
        chi2 = np.mean((innov ** 2) / S, axis=-1)
        node_flag = (chi2 > self.tau_chi2).astype(np.int64)

        K = P_pred / S
        x_upd = x_pred + K * innov
        # Reject corrupted innovation on flagged intersections
        x_safe = np.where(node_flag[:, None] == 1, x_pred, x_upd)
        x_safe = np.clip(x_safe, 0.0, caps).astype(np.float32)

        self.x_hat = x_safe
        self.P = np.where(node_flag[:, None] == 1, np.minimum(P_pred, 4.0), (1.0 - K) * P_pred)
        mod_flag = np.stack([node_flag, node_flag], axis=-1)
        return x_safe.copy(), node_flag, mod_flag


class MHEObserverDefender:
    """Moving-Horizon physics-constrained estimator with Huber residual gating."""

    def __init__(self, topo, tau_res: float = 2.8, horizon: int = 5) -> None:
        self.topo = topo
        self.n_nodes = len(topo.tls_ids)
        self.tau_res = float(tau_res)
        self.horizon = int(horizon)
        self.q_buf: List[np.ndarray] = []

    def reset(self) -> None:
        self.q_buf.clear()

    def step(
        self,
        obs: Dict[str, np.ndarray],
        prev_action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_loop = obs["y_loop"]
        y_v2i = obs["y_v2i"]
        caps = self.topo.edge_capacities

        if len(self.q_buf) == 0:
            q0 = (0.75 * y_loop + 0.25 * y_v2i).astype(np.float32)
            self.q_buf.append(q0)
            return q0, np.zeros(self.n_nodes, dtype=np.int64), np.zeros((self.n_nodes, 2), dtype=np.int64)

        q_prev = self.q_buf[-1]
        # Moving-horizon trend extrapolation + physical flow projection
        if len(self.q_buf) >= 3:
            trend = 0.5 * (self.q_buf[-1] - self.q_buf[-3])
        else:
            trend = np.zeros_like(q_prev)
        q_dyn = project_flow_conservation(
            q_prev + 0.4 * trend,
            q_prev,
            prev_action,
            caps,
            self.topo.upstream_node,
        )

        # Robust Huber-gated measurement update per modality
        err_l = np.sqrt(np.mean((y_loop - q_dyn) ** 2, axis=-1))
        err_v = np.sqrt(np.mean((y_v2i - q_dyn) ** 2, axis=-1))
        l_flag = (err_l > self.tau_res).astype(np.int64)
        v_flag = (err_v > self.tau_res * 1.4).astype(np.int64)
        node_flag = np.maximum(l_flag, v_flag)

        q_safe = q_dyn.copy()
        for i in range(self.n_nodes):
            if l_flag[i] == 0 and v_flag[i] == 0:
                q_safe[i] = 0.70 * y_loop[i] + 0.15 * y_v2i[i] + 0.15 * q_dyn[i]
            elif l_flag[i] == 1 and v_flag[i] == 0:
                q_safe[i] = 0.50 * y_v2i[i] + 0.50 * q_dyn[i]
            elif v_flag[i] == 1 and l_flag[i] == 0:
                q_safe[i] = 0.75 * y_loop[i] + 0.25 * q_dyn[i]

        q_safe = project_flow_conservation(q_safe, q_prev, prev_action, caps, self.topo.upstream_node)
        self.q_buf.append(q_safe.copy())
        if len(self.q_buf) > self.horizon:
            self.q_buf.pop(0)
        mod_flag = np.stack([l_flag, v_flag], axis=-1)
        return q_safe, node_flag, mod_flag


# =====================================================================
# 2. Classical ML Baseline: Isolation Forest
# =====================================================================

class IsolationForestDefender:
    """Node-level Isolation Forest anomaly detector with hold-last fallback."""

    def __init__(self, topo, contamination: float = 0.03, seed: int = 42) -> None:
        self.topo = topo
        self.n_nodes = len(topo.tls_ids)
        self.clf = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=seed,
            n_jobs=1,
        )
        self.tau: float = 0.0
        self.last_clean: Optional[np.ndarray] = None

    @staticmethod
    def _featurize(y_loop: np.ndarray, occ: np.ndarray, y_v2i: np.ndarray, caps: np.ndarray, u_oh: np.ndarray) -> np.ndarray:
        # [..., 14] node features
        q_norm = y_loop / np.maximum(caps, 1.0)
        v_norm = y_v2i / np.maximum(caps, 1.0)
        return np.concatenate([q_norm, occ, v_norm, u_oh], axis=-1)

    def fit(self, X_feats: np.ndarray, alpha: float = 0.05) -> None:
        self.clf.fit(X_feats)
        scores = -self.clf.decision_function(X_feats)
        self.tau = float(np.quantile(scores, 1.0 - alpha))

    def reset(self) -> None:
        self.last_clean = None

    def step(
        self,
        obs: Dict[str, np.ndarray],
        prev_action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_oh = np.zeros((self.n_nodes, 2), dtype=np.float32)
        u_oh[np.arange(self.n_nodes), prev_action] = 1.0
        feats = self._featurize(
            obs["y_loop"], obs["occ_loop"], obs["y_v2i"], self.topo.edge_capacities, u_oh
        )
        scores = -self.clf.decision_function(feats)
        node_flag = (scores > self.tau).astype(np.int64)
        y_fused = 0.8 * obs["y_loop"] + 0.2 * obs["y_v2i"]
        if self.last_clean is None:
            self.last_clean = y_fused.copy()
        q_safe = np.where(node_flag[:, None] == 1, self.last_clean, y_fused)
        self.last_clean = q_safe.copy()
        mod_flag = np.stack([node_flag, node_flag], axis=-1)
        return q_safe.astype(np.float32), node_flag, mod_flag


# =====================================================================
# 3. Neural Reconstruction Baselines: Deterministic AE & LSTM-VAE
# =====================================================================

class DeterministicAE(nn.Module):
    """Per-node autoencoder operating on instantaneous multi-source readings."""

    def __init__(self, in_dim: int = 18, hidden_dim: int = 64, latent_dim: int = 8) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.dec(self.enc(x)), min=0.0)


class LSTMVAE(nn.Module):
    """Temporal sequence GRU/LSTM Variational Autoencoder baseline."""

    def __init__(self, hidden_dim: int = 96, latent_dim: int = 16) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enc_rnn = nn.LSTM(18, hidden_dim, batch_first=True)
        self.mu = nn.Linear(hidden_dim + 4, latent_dim)
        self.logvar = nn.Linear(hidden_dim + 4, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        q_cur_obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, win, n_nodes, _ = q_hist.shape
        feats = build_node_history_features(q_hist, occ_hist, u_hist, geom)
        seq = feats.permute(0, 2, 1, 3).reshape(bsz * n_nodes, win, 18)
        _, (h_n, _) = self.enc_rnn(seq)
        h = h_n.squeeze(0).view(bsz, n_nodes, self.hidden_dim)

        enc_in = torch.cat([h, q_cur_obs / Q_SCALE], dim=-1)
        mu = self.mu(enc_in)
        logvar = torch.clamp(self.logvar(enc_in), -6.0, 4.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            z = mu
        q_hat = torch.clamp(self.dec(torch.cat([z, h], dim=-1)), min=0.0) * Q_SCALE
        return q_hat, mu, logvar


# =====================================================================
# 4. Generative SOTA Competitor: Conditional DDPM State Denoiser
# =====================================================================

class DDPMStateFilter(nn.Module):
    """Spatio-temporal conditional Denoising Diffusion Probabilistic Model (20 steps)."""

    def __init__(
        self,
        hidden_dim: int = 96,
        gat_heads: int = 4,
        n_diff_steps: int = 20,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.T = int(n_diff_steps)

        betas = torch.linspace(1e-4, 0.04, self.T)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)

        self.in_proj = nn.Sequential(nn.Linear(18, hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gat = DirectedGATLayer(hidden_dim, num_heads=gat_heads)
        self.time_emb = SinusoidalTimeEmbedding(32)
        self.eps_net = nn.Sequential(
            nn.Linear(4 + 32 + hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, 4),
        )

    def encode_ctx(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        bsz, win, n_nodes, _ = q_hist.shape
        x_hist = build_node_history_features(q_hist, occ_hist, u_hist, geom)
        h_seq = self.in_proj(x_hist).permute(0, 2, 1, 3).reshape(bsz * n_nodes, win, self.hidden_dim)
        _, h_last = self.gru(h_seq)
        h_node = h_last.squeeze(0).view(bsz, n_nodes, self.hidden_dim)
        return self.gat(h_node, adj, q_hist[:, -1] / Q_SCALE, u_hist[:, -1])

    def compute_loss(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
        q_target: torch.Tensor,
    ) -> torch.Tensor:
        ctx = self.encode_ctx(q_hist, occ_hist, u_hist, geom, adj)
        x0 = q_target / Q_SCALE
        bsz, n_nodes, _ = x0.shape
        t_idx = torch.randint(0, self.T, (bsz, n_nodes, 1), device=x0.device)
        ab = self.alpha_bar[t_idx]
        noise = torch.randn_like(x0)
        xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
        t_norm = t_idx.float() / float(self.T)
        eps_pred = self.eps_net(torch.cat([xt, self.time_emb(t_norm), ctx], dim=-1))
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def sample(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        ctx = self.encode_ctx(q_hist, occ_hist, u_hist, geom, adj)
        bsz, n_nodes, _ = ctx.shape[0], ctx.shape[1], 4
        # Deterministic DDIM-like reverse pass starting from 0.25*noise + history anchor
        x = torch.zeros((bsz, n_nodes, 4), device=ctx.device)
        for t in reversed(range(self.T)):
            t_norm = torch.full((bsz, n_nodes, 1), float(t) / float(self.T), device=ctx.device)
            eps_pred = self.eps_net(torch.cat([x, self.time_emb(t_norm), ctx], dim=-1))
            ab_t = self.alpha_bar[t]
            x0_pred = (x - torch.sqrt(1.0 - ab_t) * eps_pred) / torch.sqrt(ab_t)
            x0_pred = torch.clamp(x0_pred, 0.0, 3.0)
            if t > 0:
                ab_prev = self.alpha_bar[t - 1]
                x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1.0 - ab_prev) * eps_pred
            else:
                x = x0_pred
        return torch.clamp(x * Q_SCALE, min=0.0)


# =====================================================================
# 5. Attention SOTA Competitor: Spatio-Temporal Transformer Imputer
# =====================================================================

class STTransformerImputer(nn.Module):
    """Spatio-Temporal Transformer predicting/imputing next intersection queues."""

    def __init__(self, hidden_dim: int = 96, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(nn.Linear(18, hidden_dim), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, 16, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.05,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_tf = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.gat = DirectedGATLayer(hidden_dim, num_heads=n_heads)
        self.out_head = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        bsz, win, n_nodes, _ = q_hist.shape
        x_hist = build_node_history_features(q_hist, occ_hist, u_hist, geom)
        seq = self.in_proj(x_hist).permute(0, 2, 1, 3).reshape(bsz * n_nodes, win, self.hidden_dim)
        seq = seq + self.pos_emb[:, :win, :]
        h_tf = self.temporal_tf(seq)[:, -1, :].view(bsz, n_nodes, self.hidden_dim)
        h_sp = self.gat(h_tf, adj, q_hist[:, -1] / Q_SCALE, u_hist[:, -1])
        delta = self.out_head(torch.cat([h_sp, q_hist[:, -1] / Q_SCALE], dim=-1))
        return torch.clamp(q_hist[:, -1] + delta * Q_SCALE, min=0.0)


# =====================================================================
# 5b. 2024-2026 Cutting-Edge SOTA Competitors: ST-Mamba, PI-GNN, RF-2
# =====================================================================

class SelectiveSSMBlock(nn.Module):
    """Input-selective state-space block (Mamba-style S6 discretization)."""

    def __init__(self, hidden_dim: int = 96, d_state: int = 16) -> None:
        super().__init__()
        self.hdim = hidden_dim
        self.d_state = d_state
        self.norm = nn.LayerNorm(hidden_dim)
        self.in_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        self.dw_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, groups=hidden_dim)
        self.x_proj = nn.Linear(hidden_dim, hidden_dim + 2 * d_state)
        self.dt_proj = nn.Linear(hidden_dim, hidden_dim)
        self.log_A = nn.Parameter(torch.log(torch.arange(1, hidden_dim + 1, dtype=torch.float32) * 0.25))
        self.D = nn.Parameter(torch.ones(hidden_dim))
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*N, W, H]
        bsz_n, win, hdim = x.shape
        h_in = self.norm(x)
        xz = self.in_proj(h_in)
        u, gate = xz.chunk(2, dim=-1)
        u_conv = self.dw_conv(u.transpose(1, 2))[..., :win].transpose(1, 2)
        u_act = F.silu(u_conv)

        proj = self.x_proj(u_act)
        dt_raw, B_t, C_t = torch.split(proj, [hdim, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw))  # [BN, W, H]
        A = torch.exp(self.log_A).view(1, 1, hdim)
        B_agg = B_t.mean(dim=-1, keepdim=True)  # [BN, W, 1]
        C_agg = C_t.mean(dim=-1, keepdim=True)  # [BN, W, 1]

        state = torch.zeros((bsz_n, hdim), device=x.device, dtype=x.dtype)
        ys = []
        for t_idx in range(win):
            a_bar = torch.exp(-delta[:, t_idx, :] * A[:, 0, :])
            b_bar = delta[:, t_idx, :] * B_agg[:, t_idx, :]
            state = a_bar * state + b_bar * u_act[:, t_idx, :]
            ys.append((state * C_agg[:, t_idx, :] + self.D * u_act[:, t_idx, :]).unsqueeze(1))
        y = torch.cat(ys, dim=1) * F.silu(gate)
        return x + self.out_proj(y)


class STMambaImputer(nn.Module):
    """Spatio-Temporal Selective State-Space Model (ST-Mamba) + Directed GAT."""

    def __init__(self, hidden_dim: int = 96, gat_heads: int = 4, d_state: int = 16) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(nn.Linear(18, hidden_dim), nn.SiLU())
        self.ssm1 = SelectiveSSMBlock(hidden_dim, d_state=d_state)
        self.ssm2 = SelectiveSSMBlock(hidden_dim, d_state=d_state)
        self.gat = DirectedGATLayer(hidden_dim, num_heads=gat_heads)
        self.out_head = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        bsz, win, n_nodes, _ = q_hist.shape
        x_hist = build_node_history_features(q_hist, occ_hist, u_hist, geom)
        seq = self.in_proj(x_hist).permute(0, 2, 1, 3).reshape(bsz * n_nodes, win, self.hidden_dim)
        h_seq = self.ssm2(self.ssm1(seq))
        h_last = h_seq[:, -1, :].view(bsz, n_nodes, self.hidden_dim)
        h_sp = self.gat(h_last, adj, q_hist[:, -1] / Q_SCALE, u_hist[:, -1])
        delta = self.out_head(torch.cat([h_sp, q_hist[:, -1] / Q_SCALE], dim=-1))
        return torch.clamp(q_hist[:, -1] + delta * Q_SCALE, min=0.0)


class PIGNNObserver(nn.Module):
    """Physics-Informed Graph Neural Observer trained with conservation-law residuals."""

    def __init__(self, hidden_dim: int = 96, gat_heads: int = 4) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(nn.Linear(18, hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gat1 = DirectedGATLayer(hidden_dim, num_heads=gat_heads)
        self.gat2 = DirectedGATLayer(hidden_dim, num_heads=gat_heads)
        self.out_head = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        bsz, win, n_nodes, _ = q_hist.shape
        x_hist = build_node_history_features(q_hist, occ_hist, u_hist, geom)
        h_seq = self.in_proj(x_hist).permute(0, 2, 1, 3).reshape(bsz * n_nodes, win, self.hidden_dim)
        _, h_last = self.gru(h_seq)
        h = h_last.squeeze(0).view(bsz, n_nodes, self.hidden_dim)
        q_last_n = q_hist[:, -1] / Q_SCALE
        u_last = u_hist[:, -1]
        h = self.gat2(self.gat1(h, adj, q_last_n, u_last), adj, q_last_n, u_last)
        delta = self.out_head(torch.cat([h, q_last_n], dim=-1))
        return torch.clamp(q_hist[:, -1] + delta * Q_SCALE, min=0.0)

    def compute_physics_loss(
        self,
        q_hat: torch.Tensor,
        q_prev: torch.Tensor,
        u_prev: torch.Tensor,
        q_target: torch.Tensor,
        caps: torch.Tensor,
    ) -> torch.Tensor:
        rec = F.smooth_l1_loss(q_hat / Q_SCALE, q_target / Q_SCALE, beta=0.05)
        # Conservation penalty: penalize red-phase unphysical depletion and excessive green jump
        ns_green = (u_prev[..., 0] > 0.5).unsqueeze(-1)
        is_green = torch.cat([ns_green, ~ns_green, ns_green, ~ns_green], dim=-1)
        red_drop = torch.relu((q_prev - q_hat) - torch.where(is_green, 9.5, 1.0))
        cap_over = torch.relu(q_hat - caps)
        phys = ((red_drop / Q_SCALE) ** 2).mean() + ((cap_over / Q_SCALE) ** 2).mean()
        return rec + 0.5 * phys


class RectifiedFlowFilter(nn.Module):
    """Vanilla 2-step Optimal-Transport Flow Matching from Gaussian prior (no physics prior)."""

    def __init__(self, hidden_dim: int = 96, gat_heads: int = 4, noise_std: float = 0.35) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.noise_std = float(noise_std)
        self.in_proj = nn.Sequential(nn.Linear(18, hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gat = DirectedGATLayer(hidden_dim, num_heads=gat_heads)
        self.time_emb = SinusoidalTimeEmbedding(32)
        self.vf_net = nn.Sequential(
            nn.Linear(4 + 32 + hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, 4),
        )

    def encode_ctx(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        bsz, win, n_nodes, _ = q_hist.shape
        x_hist = build_node_history_features(q_hist, occ_hist, u_hist, geom)
        h_seq = self.in_proj(x_hist).permute(0, 2, 1, 3).reshape(bsz * n_nodes, win, self.hidden_dim)
        _, h_last = self.gru(h_seq)
        h_node = h_last.squeeze(0).view(bsz, n_nodes, self.hidden_dim)
        return self.gat(h_node, adj, q_hist[:, -1] / Q_SCALE, u_hist[:, -1])

    def compute_loss(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
        q_target: torch.Tensor,
    ) -> torch.Tensor:
        ctx = self.encode_ctx(q_hist, occ_hist, u_hist, geom, adj)
        x1 = q_target / Q_SCALE
        x0 = 0.25 + torch.randn_like(x1) * self.noise_std
        bsz, n_nodes, _ = x1.shape
        tau = torch.rand((bsz, n_nodes, 1), device=x1.device)
        x_tau = (1.0 - tau) * x0 + tau * x1
        v_pred = self.vf_net(torch.cat([x_tau, self.time_emb(tau), ctx], dim=-1))
        return F.mse_loss(v_pred, x1 - x0)

    @torch.no_grad()
    def sample(
        self,
        q_hist: torch.Tensor,
        occ_hist: torch.Tensor,
        u_hist: torch.Tensor,
        geom: torch.Tensor,
        adj: torch.Tensor,
        n_steps: int = 2,
    ) -> torch.Tensor:
        ctx = self.encode_ctx(q_hist, occ_hist, u_hist, geom, adj)
        bsz, n_nodes, _ = ctx.shape[0], ctx.shape[1], 4
        x = torch.full((bsz, n_nodes, 4), 0.25, device=ctx.device)
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t0 = torch.full((bsz, n_nodes, 1), s * dt, device=ctx.device)
            v1 = self.vf_net(torch.cat([x, self.time_emb(t0), ctx], dim=-1))
            x_e = x + dt * v1
            t1 = torch.full((bsz, n_nodes, 1), (s + 1) * dt, device=ctx.device)
            v2 = self.vf_net(torch.cat([x_e, self.time_emb(t1), ctx], dim=-1))
            x = x + 0.5 * dt * (v1 + v2)
        return torch.clamp(x * Q_SCALE, min=0.0)


# =====================================================================
# 6. Unified Neural Defender Wrapper for Closed-Loop Evaluation
# =====================================================================

class NeuralDefender:
    """Closed-loop online wrapper for AE, LSTM-VAE, DDPM, ST-Transformer, ST-Mamba(+ACI), PI-GNN, RF-2."""

    def __init__(
        self,
        kind: str,
        model: nn.Module,
        topo,
        tau: float,
        device: str = "cpu",
        use_aci: bool = False,
        aci_alpha: float = 0.05,
        aci_gamma: float = 0.038,
    ) -> None:
        self.kind = kind
        self.model = model.to(device).eval()
        self.topo = topo
        self.tau = float(tau)
        self.device = device
        self.use_aci = bool(use_aci)
        self.aci_alpha = float(aci_alpha)
        self.aci_gamma = float(aci_gamma)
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

        self.q_buf: List[np.ndarray] = []
        self.occ_buf: List[np.ndarray] = []
        self.u_buf: List[np.ndarray] = []
        self.aci_scale = np.ones(self.n_nodes, dtype=np.float32)

    def reset(self) -> None:
        self.q_buf.clear()
        self.occ_buf.clear()
        self.u_buf.clear()
        self.aci_scale.fill(1.0)

    def _hist_tensors(self, u_cur: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ql, ol = list(self.q_buf), list(self.occ_buf)
        ul = list(self.u_buf) + [u_cur]
        while len(ql) < self.win:
            ql.insert(0, ql[0])
            ol.insert(0, ol[0])
        while len(ul) < self.win:
            ul.insert(0, ul[0])
        return (
            torch.tensor(np.stack(ql[-self.win :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0),
            torch.tensor(np.stack(ol[-self.win :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0),
            torch.tensor(np.stack(ul[-self.win :], axis=0), dtype=torch.float32, device=self.device).unsqueeze(0),
        )

    @torch.no_grad()
    def step(
        self,
        obs: Dict[str, np.ndarray],
        prev_action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_loop = obs["y_loop"].astype(np.float32)
        occ_loop = obs["occ_loop"].astype(np.float32)
        y_v2i = obs["y_v2i"].astype(np.float32)
        y_fused = 0.8 * y_loop + 0.2 * y_v2i

        u_oh = np.zeros((self.n_nodes, 2), dtype=np.float32)
        u_oh[np.arange(self.n_nodes), prev_action] = 1.0

        if len(self.q_buf) < 2 and self.kind != "AE":
            self.q_buf.append(y_fused.copy())
            self.occ_buf.append(occ_loop.copy())
            if len(self.q_buf) > 1:
                self.u_buf.append(u_oh)
            return y_fused.copy(), np.zeros(self.n_nodes, dtype=np.int64), np.zeros((self.n_nodes, 2), dtype=np.int64)

        if self.kind == "AE":
            u_t = torch.tensor(u_oh, dtype=torch.float32, device=self.device).unsqueeze(0)
            y_t = torch.tensor(y_fused / Q_SCALE, dtype=torch.float32, device=self.device).unsqueeze(0)
            occ_t = torch.tensor(occ_loop, dtype=torch.float32, device=self.device).unsqueeze(0)
            inp = torch.cat([y_t, occ_t, u_t, self.geom_t], dim=-1)
            q_rec = (self.model(inp).squeeze(0).cpu().numpy() * Q_SCALE).astype(np.float32)
        else:
            q_h, o_h, u_h = self._hist_tensors(u_oh)
            if self.kind == "LSTMVAE":
                y_t = torch.tensor(y_fused, dtype=torch.float32, device=self.device).unsqueeze(0)
                q_rec_t, _, _ = self.model(q_h, o_h, u_h, self.geom_t, y_t)
                q_rec = q_rec_t.squeeze(0).cpu().numpy()
            elif self.kind == "DDPM":
                q_rec = self.model.sample(q_h, o_h, u_h, self.geom_t, self.adj_t).squeeze(0).cpu().numpy()
            elif self.kind == "STTransformer":
                q_rec = self.model(q_h, o_h, u_h, self.geom_t, self.adj_t).squeeze(0).cpu().numpy()
            elif self.kind == "STMamba":
                q_rec = self.model(q_h, o_h, u_h, self.geom_t, self.adj_t).squeeze(0).cpu().numpy()
            elif self.kind == "PIGNN":
                q_rec = self.model(q_h, o_h, u_h, self.geom_t, self.adj_t).squeeze(0).cpu().numpy()
            elif self.kind == "RF2":
                q_rec = self.model.sample(q_h, o_h, u_h, self.geom_t, self.adj_t, n_steps=2).squeeze(0).cpu().numpy()
            else:
                raise ValueError(f"Unknown model kind: {self.kind}")

        q_rec = np.clip(q_rec, 0.0, self.caps_np).astype(np.float32)
        if self.kind == "PIGNN" and len(self.q_buf) > 0:
            q_rec = project_flow_conservation(
                q_rec, self.q_buf[-1], prev_action, self.caps_np, self.topo.upstream_node
            )
        score = np.sqrt(np.mean((y_fused - q_rec) ** 2, axis=-1))
        thr = self.tau * (self.aci_scale if self.use_aci else 1.0)
        node_flag = (score > thr).astype(np.int64)
        q_safe = np.where(node_flag[:, None] == 1, q_rec, y_fused)
        if self.use_aci:
            self.aci_scale = np.clip(
                self.aci_scale * np.exp(self.aci_gamma * (node_flag.astype(np.float32) - 0.5 * self.aci_alpha)),
                0.85,
                2.25,
            )
        if len(self.occ_buf) > 0:
            occ_est = np.clip(0.85 * self.occ_buf[-1] + 0.15 * (q_safe / np.maximum(self.caps_np, 1.0)), 0.0, 1.0)
        else:
            occ_est = np.clip(q_safe / np.maximum(self.caps_np, 1.0), 0.0, 1.0)
        occ_safe = np.where(node_flag[:, None] == 1, occ_est, occ_loop).astype(np.float32)

        self.q_buf.append(q_safe.copy())
        self.occ_buf.append(occ_safe)
        self.u_buf.append(u_oh)
        mod_flag = np.stack([node_flag, node_flag], axis=-1)
        return q_safe, node_flag, mod_flag
