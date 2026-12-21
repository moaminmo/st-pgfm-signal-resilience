"""Signal controllers for networked traffic intersections.

Supports:
1. Network Max-Pressure (backpressure) controller using incoming and
   weighted downstream queue estimates.
2. Graph-Coordinated Policy Controller (lightweight neural actor trained via
   imitation/RL on clean network dynamics) to verify controller-agnostic defense.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from src.sim.networks import NetworkTopology


class MaxPressureController:
    """Network Max-Pressure traffic signal controller."""

    def __init__(self, topo: NetworkTopology, gamma: float = 0.5) -> None:
        self.topo = topo
        self.gamma = float(gamma)
        # Map outgoing edges to downstream node/direction indices when internal
        self.out_to_downstream = self._build_downstream_map(topo)

    @staticmethod
    def _build_downstream_map(topo: NetworkTopology) -> np.ndarray:
        """Return [N, 4, 2] array mapping (node, out_dir) -> (dst_node, dst_in_dir) or (-1, -1)."""
        n_nodes = len(topo.tls_ids)
        edge_to_in = {}
        for j in range(n_nodes):
            for d in range(4):
                eid = topo.in_edges[j][d]
                if eid:
                    edge_to_in[eid] = (j, d)
        mapping = np.full((n_nodes, 4, 2), -1, dtype=np.int64)
        for i in range(n_nodes):
            for d in range(4):
                out_eid = topo.out_edges[i][d]
                if out_eid in edge_to_in:
                    mapping[i, d] = edge_to_in[out_eid]
        return mapping

    def compute_pressures(self, q_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute N-S and E-W pressures [N_nodes] from approach queue matrix [N_nodes, 4]."""
        n_nodes = q_in.shape[0]
        q_out = np.zeros((n_nodes, 4), dtype=np.float32)
        for i in range(n_nodes):
            for d in range(4):
                dst_i, dst_d = self.out_to_downstream[i, d]
                if dst_i >= 0:
                    q_out[i, d] = q_in[dst_i, dst_d]

        # Phase 0 serves North (0) and South (2); Phase 1 serves East (1) and West (3)
        p_ns = (q_in[:, 0] + q_in[:, 2]) - self.gamma * (q_out[:, 0] + q_out[:, 2])
        p_ew = (q_in[:, 1] + q_in[:, 3]) - self.gamma * (q_out[:, 1] + q_out[:, 3])
        return p_ns, p_ew

    def select_actions(self, q_in: np.ndarray) -> np.ndarray:
        p_ns, p_ew = self.compute_pressures(q_in)
        return (p_ew > p_ns).astype(np.int64)


class GraphPolicyNetwork(nn.Module):
    """Decentralized graph-coordinated neural signal policy (CoLight-style)."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        # Node input: 4 normalized queues + 4 normalized capacities + 2 one-hot phase = 10
        self.node_enc = nn.Sequential(
            nn.Linear(10, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_vec = nn.Linear(hidden_dim * 2, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, node_feats: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Return phase logits [B, N, 2] given node_feats [B, N, 10] and adj [N, N]."""
        h = self.node_enc(node_feats)  # [B, N, H]
        bsz, n_nodes, hdim = h.shape
        h_i = h.unsqueeze(2).expand(bsz, n_nodes, n_nodes, hdim)
        h_j = h.unsqueeze(1).expand(bsz, n_nodes, n_nodes, hdim)
        e_ij = torch.tanh(self.attn_vec(torch.cat([h_i, h_j], dim=-1))).squeeze(-1)
        mask = adj.unsqueeze(0) + torch.eye(n_nodes, device=adj.device).unsqueeze(0)
        e_ij = e_ij.masked_fill(mask == 0, -1e9)
        alpha = torch.softmax(e_ij, dim=-1)
        m = torch.bmm(alpha, self.msg_proj(h))
        return self.head(torch.cat([h, m], dim=-1))


class GraphRLController:
    """Wrapper around trained GraphPolicyNetwork for closed-loop SUMO control."""

    def __init__(
        self,
        topo: NetworkTopology,
        model: GraphPolicyNetwork,
        device: str = "cpu",
    ) -> None:
        self.topo = topo
        self.model = model.to(device).eval()
        self.device = device
        self.adj_t = torch.tensor(topo.adj_matrix, dtype=torch.float32, device=device)
        self.caps_norm = (topo.edge_capacities / 100.0).astype(np.float32)

    @torch.no_grad()
    def select_actions(self, q_in: np.ndarray, cur_phases: np.ndarray) -> np.ndarray:
        n_nodes = q_in.shape[0]
        q_norm = (q_in / np.maximum(self.topo.edge_capacities, 1.0)).astype(np.float32)
        phase_oh = np.zeros((n_nodes, 2), dtype=np.float32)
        phase_oh[np.arange(n_nodes), cur_phases] = 1.0
        feats = np.concatenate([q_norm, self.caps_norm, phase_oh], axis=-1)
        x = torch.tensor(feats, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.model(x, self.adj_t).squeeze(0)
        return torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int64)
