"""Closed-loop multi-source SUMO environment for networked signal control.

At each control step (default 10 s), the simulator advances SUMO in 1 s
sub-steps (applying a 3 s yellow clearance phase whenever a signal switches)
and exposes:
  - Ground-truth physical queue lengths and total vehicle counts per approach.
  - Multi-source measurements: roadside loop/camera queue sensors and
    connected-vehicle (V2I) probe telemetry at a configurable penetration rate.
  - Physical transportation performance indicators including waiting time,
    completed trip travel time, throughput, fuel consumption, and CO2 emissions.
"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import libsumo as traci
    USING_LIBSUMO = True
except ImportError:
    import traci
    import sumolib
    USING_LIBSUMO = False

from src.sim.networks import NetworkTopology, generate_routes


class MultiSourceSumoEnv:
    """SUMO traffic environment with loop + V2I sensing and physical metrics."""

    def __init__(
        self,
        topo: NetworkTopology,
        demand_profile: List[Tuple[float, float, float, float]],
        cfg_sim: dict,
        cfg_sense: dict,
        cv_penetration: Optional[float] = None,
        seed: int = 42,
        work_dir: Optional[str] = None,
    ) -> None:
        self.topo = topo
        self.demand_profile = demand_profile
        self.step_len = float(cfg_sim.get("step_length_s", 1.0))
        self.ctrl_interval = int(cfg_sim.get("control_interval_s", 10))
        self.yellow_s = int(cfg_sim.get("yellow_duration_s", 3))
        self.duration_s = int(cfg_sim.get("episode_duration_s", 2400))
        self.max_steps = self.duration_s // self.ctrl_interval
        self.gamma_mp = float(cfg_sim.get("max_pressure_gamma", 0.5))

        self.cv_penetration = float(
            cv_penetration if cv_penetration is not None else cfg_sense.get("cv_penetration_default", 0.40)
        )
        self.loop_noise_std = float(cfg_sense.get("loop_queue_noise_std", 0.50))
        self.loop_occ_noise_std = float(cfg_sense.get("loop_occ_noise_std", 0.02))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.work_dir = work_dir or tempfile.mkdtemp(prefix=f"sumo_{topo.name}_")
        os.makedirs(self.work_dir, exist_ok=True)
        self.rou_file = os.path.join(self.work_dir, f"ep_{topo.name}_{seed}.rou.xml")

        self._started = False
        self.step_idx = 0
        self.cur_phases = np.zeros(len(topo.tls_ids), dtype=np.int64)
        self.cv_map: Dict[str, bool] = {}

        # Episode accumulators
        self.total_waiting_veh_s = 0.0
        self.total_co2_mg = 0.0
        self.total_fuel_mg = 0.0
        self.arrived_vehicles = 0
        self.departed_vehicles = 0
        self.veh_depart_time: Dict[str, float] = {}
        self.completed_travel_times: List[float] = []
        self.spillback_events = 0
        self.queue_history: List[float] = []
        self.edge_queue_p95_samples: List[float] = []

        # Cached flat list of all canonical incoming edges for fast TraCI reads
        self._all_in_edges = [
            eid for row in topo.in_edges for eid in row if eid
        ]
        self._all_out_edges = [
            eid for row in topo.out_edges for eid in row if eid
        ]

    def close(self) -> None:
        if self._started:
            try:
                traci.close()
            except Exception:
                pass
            self._started = False

    def reset(self, episode_seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        self.close()
        if episode_seed is not None:
            self.seed = int(episode_seed)
        self.rng = np.random.default_rng(self.seed)

        # Regenerate route file for stochastic O-D realization
        speed_max = 16.67 if "arterial" in self.topo.name else 13.89
        generate_routes(
            self.topo,
            self.rou_file,
            self.demand_profile,
            self.duration_s,
            seed=self.seed,
            speed_mps=speed_max,
        )

        sumo_bin = "sumo" if USING_LIBSUMO else sumolib.checkBinary("sumo")
        args = [
            sumo_bin,
            "-n", self.topo.net_file,
            "-r", self.rou_file,
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--step-length", f"{self.step_len:.1f}",
            "--time-to-teleport", "300",
            "--seed", str(self.seed),
        ]
        if USING_LIBSUMO:
            traci.start(args)
        else:
            traci.start(args)
        self._started = True

        self.step_idx = 0
        self.cur_phases = np.zeros(len(self.topo.tls_ids), dtype=np.int64)
        for tid in self.topo.tls_ids:
            traci.trafficlight.setPhase(tid, 0)

        self.cv_map.clear()
        self.total_waiting_veh_s = 0.0
        self.total_co2_mg = 0.0
        self.total_fuel_mg = 0.0
        self.arrived_vehicles = 0
        self.departed_vehicles = 0
        self.veh_depart_time.clear()
        self.completed_travel_times.clear()
        self.spillback_events = 0
        self.queue_history.clear()
        self.edge_queue_p95_samples.clear()

        # Advance 1 warm-up second so initial departures populate entry links
        self._advance_substep()
        return self._observe()

    def _update_fleet_tracking(self) -> None:
        t_now = float(traci.simulation.getTime())
        departed = traci.simulation.getDepartedIDList()
        for vid in departed:
            self.departed_vehicles += 1
            self.veh_depart_time[vid] = t_now
            self.cv_map[vid] = bool(self.rng.random() < self.cv_penetration)

        arrived = traci.simulation.getArrivedIDList()
        for vid in arrived:
            self.arrived_vehicles += 1
            t0 = self.veh_depart_time.pop(vid, None)
            if t0 is not None:
                self.completed_travel_times.append(t_now - t0)
            self.cv_map.pop(vid, None)

    def _advance_substep(self) -> None:
        traci.simulationStep()
        self._update_fleet_tracking()
        for eid in self._all_in_edges:
            self.total_co2_mg += float(traci.edge.getCO2Emission(eid)) * self.step_len
            self.total_fuel_mg += float(traci.edge.getFuelConsumption(eid)) * self.step_len
            self.total_waiting_veh_s += float(traci.edge.getLastStepHaltingNumber(eid)) * self.step_len

    def _observe(self) -> Dict[str, np.ndarray]:
        n_nodes = len(self.topo.tls_ids)
        q_true = np.zeros((n_nodes, 4), dtype=np.float32)
        nveh_true = np.zeros((n_nodes, 4), dtype=np.float32)
        occ_true = np.zeros((n_nodes, 4), dtype=np.float32)
        q_out_true = np.zeros((n_nodes, 4), dtype=np.float32)

        y_loop = np.zeros((n_nodes, 4), dtype=np.float32)
        occ_loop = np.zeros((n_nodes, 4), dtype=np.float32)
        y_v2i = np.zeros((n_nodes, 4), dtype=np.float32)
        speed_v2i = np.zeros((n_nodes, 4), dtype=np.float32)

        for i in range(n_nodes):
            for d in range(4):
                eid = self.topo.in_edges[i][d]
                if eid:
                    q_val = float(traci.edge.getLastStepHaltingNumber(eid))
                    n_val = float(traci.edge.getLastStepVehicleNumber(eid))
                    cap = float(self.topo.edge_capacities[i, d])
                    q_true[i, d] = q_val
                    nveh_true[i, d] = n_val
                    occ_true[i, d] = np.clip(n_val / cap, 0.0, 1.0)

                    # Source 1: Loop / stop-line detector measurement
                    y_loop[i, d] = np.clip(
                        q_val + self.rng.normal(0.0, self.loop_noise_std), 0.0, cap
                    )
                    occ_loop[i, d] = np.clip(
                        occ_true[i, d] + self.rng.normal(0.0, self.loop_occ_noise_std), 0.0, 1.0
                    )

                    # Source 2: Connected Vehicle V2I probe estimate
                    veh_ids = traci.edge.getLastStepVehicleIDs(eid)
                    cv_halt = 0
                    cv_speeds = []
                    for vid in veh_ids:
                        if self.cv_map.get(vid, False):
                            spd = float(traci.vehicle.getSpeed(vid))
                            cv_speeds.append(spd)
                            if spd < 0.5:
                                cv_halt += 1
                    est_v2i = float(cv_halt) / max(self.cv_penetration, 0.05)
                    y_v2i[i, d] = np.clip(est_v2i, 0.0, cap)
                    if cv_speeds:
                        speed_v2i[i, d] = float(np.mean(cv_speeds)) / 16.67
                    else:
                        speed_v2i[i, d] = 1.0 if q_val < 0.5 else 0.3

                out_eid = self.topo.out_edges[i][d]
                if out_eid:
                    q_out_true[i, d] = float(traci.edge.getLastStepHaltingNumber(out_eid))

        # Track physical spillback (> 85% edge capacity) and queue statistics
        occ_ratios = q_true / np.maximum(self.topo.edge_capacities, 1.0)
        self.spillback_events += int(np.sum(occ_ratios > 0.85))
        self.queue_history.append(float(np.mean(q_true)))
        self.edge_queue_p95_samples.extend(q_true.reshape(-1).tolist())

        return {
            "q_true": q_true,
            "nveh_true": nveh_true,
            "occ_true": occ_true,
            "q_out_true": q_out_true,
            "y_loop": y_loop,
            "occ_loop": occ_loop,
            "y_v2i": y_v2i,
            "speed_v2i": speed_v2i,
            "phases": self.cur_phases.copy(),
        }

    def step(self, actions: np.ndarray) -> Tuple[Dict[str, np.ndarray], bool, dict]:
        """Apply binary phase decisions [0: N-S green, 1: E-W green] for one control interval."""
        actions = np.asarray(actions, dtype=np.int64)
        switching = np.where(actions != self.cur_phases)[0]

        for i in switching:
            tid = self.topo.tls_ids[i]
            traci.trafficlight.setPhase(tid, 1 if self.cur_phases[i] == 0 else 3)

        for _ in range(self.yellow_s):
            self._advance_substep()

        for i in switching:
            tid = self.topo.tls_ids[i]
            traci.trafficlight.setPhase(tid, 0 if actions[i] == 0 else 2)
            self.cur_phases[i] = actions[i]

        green_s = max(1, self.ctrl_interval - self.yellow_s)
        for _ in range(green_s):
            self._advance_substep()

        self.step_idx += 1
        done = self.step_idx >= self.max_steps
        obs = self._observe()
        info = {"step": self.step_idx}
        return obs, done, info

    def get_episode_metrics(self) -> Dict[str, float]:
        """Return transportation operation and sustainability metrics for the episode."""
        mean_q = float(np.mean(self.queue_history)) if self.queue_history else 0.0
        p95_q = float(np.percentile(self.edge_queue_p95_samples, 95)) if self.edge_queue_p95_samples else 0.0
        att_s = float(np.mean(self.completed_travel_times)) if self.completed_travel_times else float(self.duration_s)
        avg_wait_s = self.total_waiting_veh_s / max(1, self.departed_vehicles)
        co2_kg = self.total_co2_mg / 1.0e6
        fuel_l = (self.total_fuel_mg / 1.0e6) / 0.74  # gasoline density ~0.74 kg/L
        return {
            "mean_queue_veh": mean_q,
            "p95_queue_veh": p95_q,
            "avg_travel_time_s": att_s,
            "avg_waiting_time_s": avg_wait_s,
            "throughput_veh": float(self.arrived_vehicles),
            "departed_veh": float(self.departed_vehicles),
            "spillback_events": float(self.spillback_events),
            "co2_kg": co2_kg,
            "fuel_l": fuel_l,
        }
