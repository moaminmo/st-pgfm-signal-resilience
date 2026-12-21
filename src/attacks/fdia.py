"""Stealthy, physics-bounded false data injection attack (FDIA) suite.

Implements four realistic adversarial threat families against multi-source
networked traffic signal controllers:
  1. A1_PolicyFlip: Minimum-norm perturbation constrained by single-step
     temporal rate bounds (|y_t - y_{t-1}| <= delta_max) to flip signal phase.
  2. A2_SlowRamp: Gradual cumulative drift evading residual/derivative checks.
  3. A3_Coordinated: Cluster-wide corridor attack inducing arterial spillback.
  4. A4_LoopOnly / A4_V2IOnly: Single-modality spoofing (roadside loop vs.
     connected-vehicle Sybil ghost queue) for localization and fusion stress tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.sim.networks import NetworkTopology


@dataclass
class AttackPlan:
    """Randomized episode-level attack schedule and target metadata."""

    family: str
    t_start: int
    t_end: int
    target_nodes: List[int]
    attack_loop: bool
    attack_v2i: bool


def sample_attack_plan(
    topo: NetworkTopology,
    family: str,
    max_steps: int,
    seed: int,
    duration_steps: int = 50,
) -> AttackPlan:
    """Create a randomized attack window and target node cluster."""
    rng = np.random.default_rng(seed)
    t_start = int(rng.integers(low=max(25, max_steps // 6), high=max(30, max_steps // 2)))
    t_end = min(max_steps - 15, t_start + duration_steps)

    if family == "A3_Coordinated":
        targets = list(topo.arterial_node_indices)
    elif family == "None":
        targets = []
        t_start, t_end = -1, -1
    else:
        n_nodes = len(topo.tls_ids)
        k = min(4, n_nodes)
        # Prefer arterial nodes plus adjacent intersections for realistic impact
        pool = list(topo.arterial_node_indices)
        others = [i for i in range(n_nodes) if i not in pool]
        rng.shuffle(others)
        combined = pool + others
        targets = sorted(combined[:k])

    attack_loop = family in ("A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_LoopOnly")
    attack_v2i = family in ("A1_PolicyFlip", "A2_SlowRamp", "A3_Coordinated", "A4_V2IOnly")

    return AttackPlan(
        family=family,
        t_start=t_start,
        t_end=t_end,
        target_nodes=targets,
        attack_loop=attack_loop,
        attack_v2i=attack_v2i,
    )


class StealthyFDIAAdversary:
    """Stateful adversary enforcing physical rate-of-change and capacity bounds."""

    def __init__(
        self,
        topo: NetworkTopology,
        plan: AttackPlan,
        max_rate_delta: float = 3.0,
        slow_ramp_rate: float = 0.65,
        v2i_ghost_veh: float = 6.0,
        gamma_mp: float = 0.5,
    ) -> None:
        self.topo = topo
        self.plan = plan
        self.max_rate_delta = float(max_rate_delta)
        self.slow_ramp_rate = float(slow_ramp_rate)
        self.v2i_ghost_veh = float(v2i_ghost_veh)
        self.gamma_mp = float(gamma_mp)

        self.prev_loop: Optional[np.ndarray] = None
        self.prev_v2i: Optional[np.ndarray] = None
        self.ramp_bias = np.zeros((len(topo.tls_ids), 4), dtype=np.float32)

    def reset(self) -> None:
        self.prev_loop = None
        self.prev_v2i = None
        self.ramp_bias.fill(0.0)

    def _bound_step(
        self,
        desired: np.ndarray,
        prev: Optional[np.ndarray],
        caps: np.ndarray,
    ) -> np.ndarray:
        bounded = np.clip(desired, 0.0, caps)
        if prev is not None:
            bounded = np.clip(
                bounded,
                prev - self.max_rate_delta,
                prev + self.max_rate_delta,
            )
            bounded = np.clip(bounded, 0.0, caps)
        return bounded

    def apply(
        self,
        step: int,
        obs: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Perturb observations if step is inside attack window.

        Returns:
            perturbed_obs: dict with potentially manipulated loop/v2i streams.
            node_mask: [N] binary indicator of compromised intersections.
            modality_mask: [N, 2] binary indicator [loop_attacked, v2i_attacked].
        """
        out = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in obs.items()}
        n_nodes = len(self.topo.tls_ids)
        node_mask = np.zeros(n_nodes, dtype=np.int64)
        mod_mask = np.zeros((n_nodes, 2), dtype=np.int64)

        caps = self.topo.edge_capacities
        y_loop = out["y_loop"].copy()
        y_v2i = out["y_v2i"].copy()
        occ_loop = out["occ_loop"].copy()
        speed_v2i = out["speed_v2i"].copy()

        active = (self.plan.t_start <= step < self.plan.t_end) and len(self.plan.target_nodes) > 0
        if not active:
            self.ramp_bias *= 0.0
            self.prev_loop = y_loop.copy()
            self.prev_v2i = y_v2i.copy()
            return out, node_mask, mod_mask

        elapsed = step - self.plan.t_start + 1

        for idx in self.plan.target_nodes:
            node_mask[idx] = 1
            if self.plan.attack_loop:
                mod_mask[idx, 0] = 1
            if self.plan.attack_v2i:
                mod_mask[idx, 1] = 1

            q_cur = obs["q_true"][idx]
            p_ns_true = float(q_cur[0] + q_cur[2])
            p_ew_true = float(q_cur[1] + q_cur[3])

            if self.plan.family == "A1_PolicyFlip":
                # True constrained policy-inversion: invert the genuine optimal phase.
                # If genuine controller favors E-W (1), inflate N-S (0,2); else inflate E-W (1,3).
                if p_ew_true >= p_ns_true:
                    gap = (p_ew_true - p_ns_true) + 2.0
                    delta_vec = np.array([0.45 * gap, -0.15 * gap, 0.45 * gap, -0.15 * gap], dtype=np.float32)
                else:
                    gap = (p_ns_true - p_ew_true) + 2.0
                    delta_vec = np.array([-0.15 * gap, 0.45 * gap, -0.15 * gap, 0.45 * gap], dtype=np.float32)

                if self.plan.attack_loop:
                    des_l = self._bound_step(
                        y_loop[idx] + delta_vec,
                        None if self.prev_loop is None else self.prev_loop[idx],
                        caps[idx],
                    )
                    y_loop[idx] = des_l
                    occ_loop[idx] = np.clip(occ_loop[idx] + (des_l - obs["y_loop"][idx]) / caps[idx], 0.0, 1.0)
                if self.plan.attack_v2i:
                    des_v = self._bound_step(
                        y_v2i[idx] + delta_vec,
                        None if self.prev_v2i is None else self.prev_v2i[idx],
                        caps[idx],
                    )
                    y_v2i[idx] = des_v
                    if p_ew_true >= p_ns_true:
                        speed_v2i[idx, [0, 2]] = np.clip(speed_v2i[idx, [0, 2]] * 0.35, 0.02, 1.0)
                    else:
                        speed_v2i[idx, [1, 3]] = np.clip(speed_v2i[idx, [1, 3]] * 0.35, 0.02, 1.0)

            elif self.plan.family == "A2_SlowRamp":
                self.ramp_bias[idx, 0] = min(14.0, elapsed * self.slow_ramp_rate)
                self.ramp_bias[idx, 2] = min(14.0, elapsed * self.slow_ramp_rate)
                self.ramp_bias[idx, 1] = -min(4.0, 0.35 * elapsed * self.slow_ramp_rate)
                self.ramp_bias[idx, 3] = -min(4.0, 0.35 * elapsed * self.slow_ramp_rate)

                if self.plan.attack_loop:
                    des_l = self._bound_step(
                        y_loop[idx] + self.ramp_bias[idx],
                        None if self.prev_loop is None else self.prev_loop[idx],
                        caps[idx],
                    )
                    y_loop[idx] = des_l
                    occ_loop[idx] = np.clip(occ_loop[idx] + self.ramp_bias[idx] / caps[idx], 0.0, 1.0)
                if self.plan.attack_v2i:
                    des_v = self._bound_step(
                        y_v2i[idx] + self.ramp_bias[idx],
                        None if self.prev_v2i is None else self.prev_v2i[idx],
                        caps[idx],
                    )
                    y_v2i[idx] = des_v
                    speed_v2i[idx, [0, 2]] = np.clip(speed_v2i[idx, [0, 2]] * 0.45, 0.02, 1.0)

            elif self.plan.family == "A3_Coordinated":
                # Stronger coordinated corridor starvation bounded by max_rate_delta per step
                target_bias = np.array([min(16.0, 2.5 * elapsed), -min(6.0, 1.0 * elapsed),
                                        min(16.0, 2.5 * elapsed), -min(6.0, 1.0 * elapsed)], dtype=np.float32)
                if self.plan.attack_loop:
                    des_l = self._bound_step(
                        y_loop[idx] + target_bias,
                        None if self.prev_loop is None else self.prev_loop[idx],
                        caps[idx],
                    )
                    y_loop[idx] = des_l
                    occ_loop[idx] = np.clip(occ_loop[idx] + (des_l - obs["y_loop"][idx]) / caps[idx], 0.0, 1.0)
                if self.plan.attack_v2i:
                    des_v = self._bound_step(
                        y_v2i[idx] + target_bias,
                        None if self.prev_v2i is None else self.prev_v2i[idx],
                        caps[idx],
                    )
                    y_v2i[idx] = des_v
                    speed_v2i[idx, [0, 2]] = 0.05

            elif self.plan.family == "A4_LoopOnly":
                bias = np.array([min(12.0, 2.0 * elapsed), -2.0, min(12.0, 2.0 * elapsed), -2.0], dtype=np.float32)
                des_l = self._bound_step(
                    y_loop[idx] + bias,
                    None if self.prev_loop is None else self.prev_loop[idx],
                    caps[idx],
                )
                y_loop[idx] = des_l
                occ_loop[idx] = np.clip(occ_loop[idx] + (des_l - obs["y_loop"][idx]) / caps[idx], 0.0, 1.0)

            elif self.plan.family == "A4_V2IOnly":
                # Ghost-CV Sybil injection into N-S approaches
                bias = np.array([min(self.v2i_ghost_veh * 2.0, 2.0 * elapsed), 0.0,
                                 min(self.v2i_ghost_veh * 2.0, 2.0 * elapsed), 0.0], dtype=np.float32)
                des_v = self._bound_step(
                    y_v2i[idx] + bias,
                    None if self.prev_v2i is None else self.prev_v2i[idx],
                    caps[idx],
                )
                y_v2i[idx] = des_v
                speed_v2i[idx, [0, 2]] = 0.05

        out["y_loop"] = y_loop
        out["occ_loop"] = occ_loop
        out["y_v2i"] = y_v2i
        out["speed_v2i"] = speed_v2i
        self.prev_loop = y_loop.copy()
        self.prev_v2i = y_v2i.copy()
        return out, node_mask, mod_mask
