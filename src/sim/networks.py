"""SUMO network topology generators and canonical graph extractors.

Builds two multi-intersection road networks:
1. ``grid_4x4``: 16 homogeneous signalized intersections (250 m blocks, 2 lanes).
2. ``arterial_3x4``: 12 heterogeneous signalized intersections with unequal
   block lengths, mixed lane counts (2 vs. 3 lanes), and speed limits.

Both networks expose an identical canonical per-intersection schema with
four directional approaches [N, E, S, W] and directed upstream-downstream
adjacency so graph-based models transfer zero-shot across topologies.
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import sumolib


DIRS = ("N", "E", "S", "W")


@dataclass
class NetworkTopology:
    """Canonical graph representation of a SUMO signalized road network."""

    name: str
    net_file: str
    tls_ids: List[str]
    # [N_nodes, 4] incoming edge IDs ordered as [N, E, S, W]
    in_edges: List[List[str]]
    # [N_nodes, 4] outgoing edge IDs ordered as [N, E, S, W] (for downstream coupling)
    out_edges: List[List[str]]
    # Per-TLS phase edge mapping: ns_in, ns_out, ew_in, ew_out
    tls_phase_edges: Dict[str, Tuple[List[str], List[str], List[str], List[str]]]
    # [N_nodes, 4] link length (m), lane count, max vehicle capacity
    edge_lengths_m: np.ndarray
    edge_lanes: np.ndarray
    edge_capacities: np.ndarray
    # Directed spatial adjacency: adj[dst, src] = 1 if src feeds dst
    adj_matrix: np.ndarray
    # Approach-level upstream source mapping: upstream_node[dst, d] = src_idx or -1
    upstream_node: np.ndarray
    # Node coordinates [N_nodes, 2]
    coords: np.ndarray
    # Boundary entry/exit edges for demand generation
    boundary_in_edges: List[str]
    boundary_out_edges: List[str]
    arterial_node_indices: List[int]


def _approach_direction(from_xy: Tuple[float, float], to_xy: Tuple[float, float]) -> int:
    """Classify an incoming edge into [0:N, 1:E, 2:S, 3:W] relative to target node."""
    dx = from_xy[0] - to_xy[0]
    dy = from_xy[1] - to_xy[1]
    angle = math.degrees(math.atan2(dy, dx)) % 360.0
    if 45.0 <= angle < 135.0:
        return 0  # From North
    if angle >= 315.0 or angle < 45.0:
        return 1  # From East
    if 225.0 <= angle < 315.0:
        return 2  # From South
    return 3      # From West


def build_grid_4x4(out_dir: str, cfg: dict) -> str:
    """Generate the 4x4 homogeneous signalized SUMO network."""
    os.makedirs(out_dir, exist_ok=True)
    net_file = os.path.join(out_dir, "grid_4x4.net.xml")
    netgen = sumolib.checkBinary("netgenerate")
    cmd = [
        netgen,
        "--grid",
        f"--grid.number={int(cfg.get('rows', 4))}",
        f"--grid.length={float(cfg.get('block_length_m', 250.0))}",
        f"--grid.attach-length={float(cfg.get('attach_length_m', 200.0))}",
        f"--default.lanenumber={int(cfg.get('lanes', 2))}",
        f"--default.speed={float(cfg.get('speed_mps', 13.89))}",
        "--tls.guess=true",
        "--no-turnarounds=true",
        "--no-warnings=true",
        "-o",
        net_file,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return net_file


def build_arterial_3x4(out_dir: str, cfg: dict) -> str:
    """Generate the heterogeneous 3x4 urban arterial corridor via netconvert."""
    os.makedirs(out_dir, exist_ok=True)
    nod_file = os.path.join(out_dir, "arterial_3x4.nod.xml")
    edg_file = os.path.join(out_dir, "arterial_3x4.edg.xml")
    net_file = os.path.join(out_dir, "arterial_3x4.net.xml")

    rows = int(cfg.get("rows", 3))
    cols = int(cfg.get("cols", 4))
    col_sp = [float(x) for x in cfg["col_spacings_m"]]
    row_sp = [float(x) for x in cfg["row_spacings_m"]]
    art_row = int(cfg.get("arterial_row", 1))
    art_lanes = int(cfg.get("arterial_lanes", 3))
    art_speed = float(cfg.get("arterial_speed_mps", 16.67))
    cross_lanes = int(cfg.get("cross_lanes", 2))
    cross_speed = float(cfg.get("cross_speed_mps", 11.11))

    # Cumulative x coordinates: col_sp has len = cols + 1
    xs = [0.0]
    for d in col_sp:
        xs.append(xs[-1] + d)
    ys = [0.0]
    for d in row_sp:
        ys.append(ys[-1] + d)

    nodes_xml = ["<nodes>"]
    # Internal signalized intersections: c in 1..cols, r in 1..rows
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            nid = f"J_{r}_{c}"
            nodes_xml.append(
                f'  <node id="{nid}" x="{xs[c]:.1f}" y="{ys[r]:.1f}" type="traffic_light"/>'
            )
    # Boundary priority nodes
    for c in range(1, cols + 1):
        nodes_xml.append(f'  <node id="bottom_{c}" x="{xs[c]:.1f}" y="{ys[0]:.1f}" type="priority"/>')
        nodes_xml.append(f'  <node id="top_{c}" x="{xs[c]:.1f}" y="{ys[-1]:.1f}" type="priority"/>')
    for r in range(1, rows + 1):
        nodes_xml.append(f'  <node id="left_{r}" x="{xs[0]:.1f}" y="{ys[r]:.1f}" type="priority"/>')
        nodes_xml.append(f'  <node id="right_{r}" x="{xs[-1]:.1f}" y="{ys[r]:.1f}" type="priority"/>')
    nodes_xml.append("</nodes>")

    edges_xml = ["<edges>"]

    def add_bidir(u: str, v: str, lanes: int, speed: float) -> None:
        edges_xml.append(f'  <edge id="{u}_to_{v}" from="{u}" to="{v}" numLanes="{lanes}" speed="{speed:.2f}"/>')
        edges_xml.append(f'  <edge id="{v}_to_{u}" from="{v}" to="{u}" numLanes="{lanes}" speed="{speed:.2f}"/>')

    # Horizontal corridors
    for r in range(1, rows + 1):
        is_art = r == (art_row + 1)
        lanes = art_lanes if is_art else cross_lanes
        spd = art_speed if is_art else cross_speed
        add_bidir(f"left_{r}", f"J_{r}_1", lanes, spd)
        for c in range(1, cols):
            add_bidir(f"J_{r}_{c}", f"J_{r}_{c+1}", lanes, spd)
        add_bidir(f"J_{r}_{cols}", f"right_{r}", lanes, spd)

    # Vertical cross streets
    for c in range(1, cols + 1):
        add_bidir(f"bottom_{c}", f"J_1_{c}", cross_lanes, cross_speed)
        for r in range(1, rows):
            add_bidir(f"J_{r}_{c}", f"J_{r+1}_{c}", cross_lanes, cross_speed)
        add_bidir(f"J_{rows}_{c}", f"top_{c}", cross_lanes, cross_speed)

    edges_xml.append("</edges>")

    with open(nod_file, "w", encoding="utf-8") as f:
        f.write("\n".join(nodes_xml) + "\n")
    with open(edg_file, "w", encoding="utf-8") as f:
        f.write("\n".join(edges_xml) + "\n")

    netconvert = sumolib.checkBinary("netconvert")
    cmd = [
        netconvert,
        "--node-files", nod_file,
        "--edge-files", edg_file,
        "--no-turnarounds=true",
        "--no-warnings=true",
        "-o", net_file,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return net_file


def extract_topology(name: str, net_file: str, cfg_sim: dict, arterial_row: int = 1) -> NetworkTopology:
    """Parse a SUMO .net.xml file into the canonical graph representation."""
    net = sumolib.net.readNet(net_file, withPrograms=True)
    tls_objs = sorted(net.getTrafficLights(), key=lambda t: t.getID())
    tls_ids = [t.getID() for t in tls_objs]
    n_nodes = len(tls_ids)
    id_to_idx = {tid: i for i, tid in enumerate(tls_ids)}

    in_edges: List[List[str]] = [[""] * 4 for _ in range(n_nodes)]
    out_edges: List[List[str]] = [[""] * 4 for _ in range(n_nodes)]
    edge_lengths = np.zeros((n_nodes, 4), dtype=np.float32)
    edge_lanes = np.zeros((n_nodes, 4), dtype=np.float32)
    edge_caps = np.zeros((n_nodes, 4), dtype=np.float32)
    coords = np.zeros((n_nodes, 2), dtype=np.float32)
    upstream_node = np.full((n_nodes, 4), -1, dtype=np.int64)
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    tls_phase_edges: Dict[str, Tuple[List[str], List[str], List[str], List[str]]] = {}

    eff_veh_len = float(cfg_sim.get("vehicle_length_eff_m", 7.5))

    for i, tls_obj in enumerate(tls_objs):
        tid = tls_obj.getID()
        node = net.getNode(tid)
        node_xy = node.getCoord()
        coords[i] = [node_xy[0], node_xy[1]]

        # Incoming edges ordered by [N, E, S, W]
        for edge in node.getIncoming():
            if edge.isSpecial():
                continue
            from_node = edge.getFromNode()
            d = _approach_direction(from_node.getCoord(), node_xy)
            in_edges[i][d] = edge.getID()
            length_m = float(edge.getLength())
            lanes_n = float(edge.getLaneNumber())
            edge_lengths[i, d] = length_m
            edge_lanes[i, d] = lanes_n
            edge_caps[i, d] = max(1.0, (length_m / eff_veh_len) * lanes_n)
            from_id = from_node.getID()
            if from_id in id_to_idx:
                src_idx = id_to_idx[from_id]
                upstream_node[i, d] = src_idx
                adj[i, src_idx] = 1.0

        # Outgoing edges ordered by [N, E, S, W] relative to node
        for edge in node.getOutgoing():
            if edge.isSpecial():
                continue
            d = _approach_direction(edge.getToNode().getCoord(), node_xy)
            out_edges[i][d] = edge.getID()

        # Phase mapping from TLS program
        prog = list(tls_obj.getPrograms().values())[0]
        phases = prog.getPhases()
        st0 = phases[0].state
        st2 = phases[2].state
        ns_in, ns_out, ew_in, ew_out = set(), set(), set(), set()
        for in_lane, out_lane, link_idx in tls_obj.getConnections():
            if st0[link_idx] in ("G", "g"):
                ns_in.add(in_lane.getEdge().getID())
                ns_out.add(out_lane.getEdge().getID())
            if st2[link_idx] in ("G", "g"):
                ew_in.add(in_lane.getEdge().getID())
                ew_out.add(out_lane.getEdge().getID())
        tls_phase_edges[tid] = (sorted(ns_in), sorted(ns_out), sorted(ew_in), sorted(ew_out))

    boundary_in = [
        e.getID()
        for e in net.getEdges()
        if not e.isSpecial() and e.getFromNode().getID() not in id_to_idx
    ]
    boundary_out = [
        e.getID()
        for e in net.getEdges()
        if not e.isSpecial() and e.getToNode().getID() not in id_to_idx
    ]

    if name == "arterial_3x4":
        art_nodes = [i for i, tid in enumerate(tls_ids) if tid.startswith(f"J_{arterial_row + 1}_")]
    else:
        # Middle horizontal arterial row in grid_4x4 (e.g. A1, B1, C1, D1)
        art_nodes = [i for i, tid in enumerate(tls_ids) if tid.endswith("1")]

    return NetworkTopology(
        name=name,
        net_file=net_file,
        tls_ids=tls_ids,
        in_edges=in_edges,
        out_edges=out_edges,
        tls_phase_edges=tls_phase_edges,
        edge_lengths_m=edge_lengths,
        edge_lanes=edge_lanes,
        edge_capacities=edge_caps,
        adj_matrix=adj,
        upstream_node=upstream_node,
        coords=coords,
        boundary_in_edges=sorted(boundary_in),
        boundary_out_edges=sorted(boundary_out),
        arterial_node_indices=art_nodes,
    )


def generate_routes(
    topo: NetworkTopology,
    rou_file: str,
    demand_profile: Sequence[Tuple[float, float, float, float]],
    duration_s: int,
    seed: int,
    speed_mps: float = 16.67,
) -> int:
    """Generate time-varying O-D vehicle routes for a SUMO episode."""
    net = sumolib.net.readNet(topo.net_file)
    rng = np.random.default_rng(seed)

    in_edges = [net.getEdge(eid) for eid in topo.boundary_in_edges]
    out_edges = [net.getEdge(eid) for eid in topo.boundary_out_edges]

    # Classify boundary entry/exit edges by side (horizontal vs vertical)
    horiz_in = [
        e for e in in_edges
        if abs(e.getToNode().getCoord()[0] - e.getFromNode().getCoord()[0])
        > abs(e.getToNode().getCoord()[1] - e.getFromNode().getCoord()[1])
    ]
    vert_in = [e for e in in_edges if e not in horiz_in]

    # Precompute valid shortest paths (src_id, dst_id) -> edge sequence
    valid_paths: Dict[Tuple[str, str], str] = {}
    for ei in in_edges:
        src_side = ei.getFromNode().getID().split("_")[0].rstrip("0123456789")
        for eo in out_edges:
            dst_side = eo.getToNode().getID().split("_")[0].rstrip("0123456789")
            if src_side == dst_side:
                continue
            path, _ = net.getShortestPath(ei, eo)
            if path and len(path) >= 2:
                valid_paths[(ei.getID(), eo.getID())] = " ".join(e.getID() for e in path)

    by_src: Dict[str, List[str]] = {}
    for (s_id, _), route_str in valid_paths.items():
        by_src.setdefault(s_id, []).append(route_str)

    trips: List[Tuple[int, int, str]] = []
    vid = 0
    for t in range(duration_s):
        lam = 0.8
        art_bias = 0.5
        for t0, t1, r_lam, r_bias in demand_profile:
            if t0 <= t < t1:
                lam = float(r_lam)
                art_bias = float(r_bias)
                break
        n_arr = int(rng.poisson(lam))
        for _ in range(n_arr):
            if horiz_in and vert_in:
                pool = horiz_in if rng.random() < art_bias else vert_in
            else:
                pool = in_edges
            src_edge = pool[int(rng.integers(0, len(pool)))]
            candidates = by_src.get(src_edge.getID())
            if not candidates:
                continue
            route_str = candidates[int(rng.integers(0, len(candidates)))]
            trips.append((t, vid, route_str))
            vid += 1

    os.makedirs(os.path.dirname(rou_file), exist_ok=True)
    with open(rou_file, "w", encoding="utf-8") as f:
        f.write("<routes>\n")
        f.write(
            f'  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" '
            f'length="5.0" minGap="2.5" maxSpeed="{speed_mps:.2f}"/>\n'
        )
        for t_dep, v_id, r_str in trips:
            f.write(
                f'  <vehicle id="v{v_id}" type="car" depart="{t_dep}" '
                f'departLane="best" departSpeed="max"><route edges="{r_str}"/></vehicle>\n'
            )
        f.write("</routes>\n")
    return len(trips)


def prepare_network(name: str, env_dir: str, cfg: dict) -> NetworkTopology:
    """Build (if needed) and extract topology for a configured network."""
    net_cfg = cfg["networks"][name]
    sim_cfg = cfg["simulation"]
    if net_cfg["type"] == "grid":
        net_file = build_grid_4x4(env_dir, net_cfg)
        return extract_topology(name, net_file, sim_cfg)
    if net_cfg["type"] == "heterogeneous_arterial":
        net_file = build_arterial_3x4(env_dir, net_cfg)
        return extract_topology(name, net_file, sim_cfg, arterial_row=int(net_cfg.get("arterial_row", 1)))
    raise ValueError(f"Unsupported network type: {net_cfg['type']}")
