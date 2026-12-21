"""Ephemeral Modal GPU runner for multi-seed training.

Generates deterministic SUMO training/calibration datasets directly inside a
cached Modal Volume (avoiding multi-megabyte uploads over local proxies), then
trains all models across seeds in parallel on L4 GPUs and returns compact
state-dict bundles back to local disk.
"""

from __future__ import annotations

import io
import os
import time
import zlib
from typing import List

import modal
import yaml


app = modal.App("trc-stpgfm-traffic-resilience")
vol = modal.Volume.from_name("trc-stpgfm-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("sumo", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0",
        "numpy>=1.26",
        "pyyaml>=6.0",
        "scikit-learn>=1.4",
        "eclipse-sumo==1.29.0",
        "traci==1.29.0",
        "sumolib==1.29.0",
        "libsumo==1.29.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("configs", remote_path="/root/project/configs")
)


@app.function(image=image, cpu=8.0, timeout=600, volumes={"/vol": vol})
def ensure_modal_datasets() -> str:
    import sys

    sys.path.insert(0, "/root/project")
    import numpy as np
    from src.sim.generate_dataset import _collect_split
    from src.sim.networks import prepare_network

    os.makedirs("/vol/data", exist_ok=True)
    with open("/root/project/configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cv_p = float(cfg["sensing"]["cv_penetration_default"])
    for net_name, n_train, n_cal, seed_base in [
        ("grid_4x4", 24, 6, 1000),
        ("arterial_3x4", 18, 6, 2000),
    ]:
        tr_path = f"/vol/data/{net_name}_train.npz"
        ca_path = f"/vol/data/{net_name}_cal.npz"
        if os.path.exists(tr_path) and os.path.exists(ca_path):
            print(f"[MODAL] Cached datasets present for {net_name}.")
            continue
        topo = prepare_network(net_name, "/tmp/env_sumo", cfg)
        demand = cfg["networks"][net_name]["demand_profile"]
        train_seeds = [seed_base + i for i in range(n_train)]
        cal_seeds = [seed_base + 500 + i for i in range(n_cal)]
        print(f"[MODAL] Generating {net_name}: {n_train} train + {n_cal} cal episodes...")
        tr_data = _collect_split(topo, demand, cfg, train_seeds, cv_p, workers=8)
        ca_data = _collect_split(topo, demand, cfg, cal_seeds, cv_p, workers=8)
        np.savez_compressed(tr_path, **tr_data)
        np.savez_compressed(ca_path, **ca_data)

    vol.commit()
    return "ok"


@app.function(image=image, gpu="L4", timeout=900, volumes={"/vol": vol})
def train_one_seed_gpu(
    seed: int,
    train_net: str = "grid_4x4",
    train_baselines: bool = True,
) -> bytes:
    import sys

    sys.path.insert(0, "/root/project")
    import numpy as np
    import torch
    from src.modal_jobs.train_pipeline import train_and_calibrate_bundle

    t0 = time.time()
    with open("/root/project/configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    vol.reload()
    tr_npz = dict(np.load(f"/vol/data/{train_net}_train.npz"))
    ca_npz = dict(np.load(f"/vol/data/{train_net}_cal.npz"))

    bundle = train_and_calibrate_bundle(
        tr_npz,
        ca_npz,
        cfg,
        seed=int(seed),
        train_baselines=train_baselines,
        device_str="cuda",
    )
    elapsed = time.time() - t0
    print(f"[MODAL] {train_net} seed={seed} done in {elapsed:.1f}s on L4.")

    os.makedirs("/vol/checkpoints", exist_ok=True)
    torch.save({"bundle": bundle, "elapsed_s": elapsed}, f"/vol/checkpoints/{train_net}_seed{seed}.pt")
    vol.commit()

    buf = io.BytesIO()
    torch.save({"bundle": bundle, "elapsed_s": elapsed}, buf)
    return zlib.compress(buf.getvalue(), level=6)


@app.local_entrypoint()
def main(
    seeds: str = "42,101,202,303,404",
    net: str = "grid_4x4",
    baselines: bool = True,
) -> None:
    import torch

    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
    os.makedirs("results/checkpoints", exist_ok=True)

    print("[LOCAL] Ensuring SUMO datasets exist in Modal Volume...")
    ensure_modal_datasets.remote()

    print(f"[LOCAL] Launching parallel L4 GPU training for {net} seeds={seed_list}...")
    seed_results = {}
    total_gpu_s = 0.0
    for s, compressed in zip(
        seed_list,
        train_one_seed_gpu.map(
            seed_list,
            kwargs={"train_net": net, "train_baselines": baselines},
        ),
    ):
        raw = zlib.decompress(compressed)
        obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        seed_results[int(s)] = obj["bundle"]
        total_gpu_s += float(obj["elapsed_s"])
        print(
            f"[LOCAL] Received seed={s} ({len(compressed)/1024:.0f} KB, "
            f"GPU={obj['elapsed_s']:.1f}s) | th={obj['bundle']['thresholds'].get('st_pgfm')}"
        )

    out_path = f"results/checkpoints/{net}_bundle.pt"
    torch.save({"network": net, "elapsed_s": total_gpu_s, "seeds": seed_results}, out_path)
    print(f"[LOCAL] Saved {out_path} | Total GPU time across seeds: {total_gpu_s:.1f}s")


@app.function(image=image, cpu=1.0, timeout=600, volumes={"/vol": vol})
def save_bundle_to_vol(net: str, seeds: List[int], compressed_list: List[bytes]) -> str:
    import torch

    os.makedirs("/vol/checkpoints", exist_ok=True)
    seed_results = {}
    total_gpu_s = 0.0
    for s, comp in zip(seeds, compressed_list):
        obj = torch.load(io.BytesIO(zlib.decompress(comp)), map_location="cpu", weights_only=False)
        seed_results[int(s)] = obj["bundle"]
        total_gpu_s += float(obj["elapsed_s"])
    vp = f"/vol/checkpoints/{net}_bundle.pt"
    torch.save({"network": net, "elapsed_s": total_gpu_s, "seeds": seed_results}, vp)
    vol.commit()
    return vp
