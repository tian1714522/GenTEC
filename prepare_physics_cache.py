"""Precompute reusable FP32 target spatial terms without running the network."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from physics1 import PhysicsConfig
from physics_acceleration import collect_target_operators, target_physics_cache_info
from loss1 import StateScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", choices=("train", "train_ddp"), default="train")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "physics_cache")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_windows", type=int)
    args = parser.parse_args()
    if args.num_workers < 0 or (args.max_windows is not None and args.max_windows < 1):
        parser.error("num_workers must be nonnegative and max_windows must be positive")
    if not Path(__file__).with_name(args.entry + ".py").is_file():
        parser.error(f"No local {args.entry}.py in this project")
    entry = importlib.import_module(args.entry)
    factory = getattr(entry, "build_rolling_dataset", entry.build_dataset)
    dataset = factory()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
                        collate_fn=entry.collate_gim_wam_ipe)
    device = torch.device(args.device)
    scaler = StateScaler()
    cfg = PhysicsConfig(target_cache_directory=str(args.output.resolve()),
                        target_cache_max_gb=entry.PHYSICS_TARGET_CACHE_GB,
                        target_cache_cpu_max_gb=entry.PHYSICS_TARGET_CPU_CACHE_GB,
                        target_cache_chunk_frames=entry.PHYSICS_TARGET_CHUNK_FRAMES)
    started = time.perf_counter()
    windows = 0
    with torch.no_grad():
        for batch in loader:
            physical, cond = entry.prepare_batch(batch, device)
            # Reproduce the exact target state consumed by compute_total_loss.
            target = scaler.to_physical_space(scaler.to_model_space(physical))
            collect_target_operators(target, cond, cfg, cache_tag=tuple(vars(scaler).items()), assemble=False)
            windows += 1
            if windows == 1 or windows % 100 == 0:
                print(f"windows={windows}/{len(dataset)} cache={target_physics_cache_info()}", flush=True)
            if args.max_windows is not None and windows >= args.max_windows:
                break
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(windows=windows, seconds=time.perf_counter() - started,
                  dataset_token=dataset.physics_cache_token, cache=target_physics_cache_info(),
                  note="Per-frame spatial/log fields only; time differences are assembled per window.")
    (args.output / "precompute_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
