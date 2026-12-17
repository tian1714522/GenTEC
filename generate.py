"""Generate electron density and TEC from a Rolling checkpoint by DDIM sampling."""

from argparse import ArgumentParser
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import test_generation as evaluation
from geospace_template import COORDINATES, DRIVERS, collect_template_fields
from memory_adapter import bounded_memory
from physics1 import compute_tec_from_ne
from precision_runtime import initialize_precision


def build_parser():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test_start", "--start_time", required=True, help="Start with a UTC offset")
    parser.add_argument("--output_dir", type=Path, required=True, help="Destination for the generated fields and run settings")
    parser.add_argument("--wam_template", type=Path, help="Full WAM NetCDF or a [7,Z,Y,X] .npy template")
    parser.add_argument("--ipe_template", type=Path, help="Full IPE NetCDF or a [10,Z,Y,X] .npy template")
    parser.add_argument("--download_wamipe", action="store_true", help="Fetch NOAA WAM and IPE templates")
    parser.add_argument("--wam_url")
    parser.add_argument("--ipe_url")
    parser.add_argument("--download_dir", type=Path, default=Path("data/wamipe_template"))
    parser.add_argument("--coor_json", type=Path, help="Coordinate .npy paths, relative to the JSON file")
    for name in COORDINATES:
        parser.add_argument("--" + name, type=Path)
    for name in ("ipe_altitude_unit", "wam_height_unit"):
        parser.add_argument("--" + name, choices=("m", "km"))
    parser.add_argument("--drivers_json", type=Path, help="OMNI drivers as constants or per-frame series")
    parser.add_argument("--omni_csv_path", "--omni_file", type=Path, help="OMNI CSV or OMNI2 DAT")
    parser.add_argument("--omni_mode", choices=("daily", "fixed"))
    parser.add_argument("--omni_lag_days", type=float)
    for name in DRIVERS:
        parser.add_argument("--" + name, type=float, help="Override the named OMNI driver")
    for name in ("local_lat_min", "local_lat_max", "local_lon_min", "local_lon_max"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--max_windows", type=int, default=1)
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=950714)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), help="Defaults to the checkpoint policy")
    parser.add_argument("--prediction_type", choices=("x0", "eps", "v"))
    for name in ("history_frames", "suffix_len", "timesteps"):
        parser.add_argument("--" + name, type=int)
    for name in ("beta_start", "beta_end", "cadence_hours"):
        parser.add_argument("--" + name, type=float)
    return parser


def resolve_settings(args, checkpoint):
    config = checkpoint.get("config", {})
    train = evaluation.rolling_train
    setting_keys = {
        "history_frames": "HISTORY_LEN", "suffix_len": "SUFFIX_LEN", "omni_mode": "OMNI_UPDATE_MODE",
        "prediction_type": "PREDICTION_TYPE", "timesteps": "TIMESTEPS", "beta_start": "BETA_START",
        "beta_end": "BETA_END", "cadence_hours": "CADENCE_HOURS",
    }
    for field, key in setting_keys.items():
        if getattr(args, field) is None:
            value = evaluation._checkpoint_value(config, key, getattr(train, key))
            setattr(args, field, value)
    args.backend = "rolling"
    args.window_size = args.history_frames + args.suffix_len
    if args.omni_lag_days is None:
        args.omni_lag_days = 1.0 if args.omni_csv_path else 0.0
    saved_precision = config.get("PRECISION", {})
    if args.precision is None:
        if isinstance(saved_precision, dict):
            args.precision = saved_precision.get("effective")
        else:
            args.precision = saved_precision
        if args.precision is None:
            amp_enabled = config.get("AMP_ENABLED", config.get("USE_AMP", False))
            args.precision = config.get("AMP_DTYPE") if amp_enabled else "fp32"
            args.precision = args.precision or "fp32"

    if args.history_frames < 0 or min(args.suffix_len, args.timesteps, args.max_windows, args.ddim_steps) < 1:
        raise ValueError("History frames must be nonnegative, and suffix, windows and step counts must be positive")
    if not 0 <= args.eta <= 1 or not 0 < args.beta_start <= args.beta_end < 1:
        raise ValueError("Require eta in [0, 1] and 0 < beta_start <= beta_end < 1")
    if not math.isfinite(args.cadence_hours) or args.cadence_hours <= 0:
        raise ValueError("Cadence must be finite and positive")
    if not math.isfinite(args.omni_lag_days) or args.omni_lag_days < 0:
        raise ValueError("OMNI lag must be finite and nonnegative")
    if args.omni_mode not in ("daily", "fixed") or args.prediction_type not in ("x0", "eps", "v"):
        raise ValueError("Unsupported OMNI mode or diffusion prediction type")
    remote = args.download_wamipe or args.wam_url or args.ipe_url
    if not remote and not (args.wam_template and args.ipe_template):
        raise ValueError("Supply --wam_template and --ipe_template, or select a WAM–IPE template download")


def write_outputs(fields, directory, seed):
    density = np.asarray(fields["generated_ne"], dtype=np.float32)
    altitude_m = np.asarray(fields["altitude"], dtype=np.float64)
    times = np.asarray(fields["time_unix"], dtype=np.float64)
    latitude = np.asarray(fields["latitude"], dtype=np.float64)
    longitude = np.asarray(fields["longitude"], dtype=np.float64)
    if density.shape != (len(times), len(altitude_m), len(latitude), len(longitude)):
        raise ValueError("Generated density does not match the output coordinates")
    tec = compute_tec_from_ne(torch.from_numpy(density.astype(np.float64))[None, None],
                             torch.from_numpy(altitude_m), target_unit="TECU").numpy()[0, 0]
    if not np.isfinite(tec).all():
        raise FloatingPointError("Nonfinite generated TEC")

    def json_default(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / "sample"
        staged.mkdir()
        np.savez_compressed(staged / "generated_fields.npz", ne_m3=density, tec_native_tecu=tec,
                            altitude_km=altitude_m / 1000.0, latitude_deg=latitude, longitude_deg=longitude,
                            time_unix=times, seed=np.int64(seed),
                            boundary_indices=np.asarray(fields["boundary_indices"], dtype=np.int64),
                            segment_starts=np.asarray(fields["segment_starts"], dtype=np.int64))
        (staged / "run_config.json").write_text(
            json.dumps(fields["run"], default=json_default, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staged.rename(directory)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    directory = args.output_dir.resolve()
    if directory.exists():
        parser.error(f"Output path already exists: {directory}")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    with args.checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checkpoint_hash.update(block)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    resolve_settings(args, checkpoint)
    precision = initialize_precision(args.precision, device)

    def sample_window(model, condition, history, length, schedule, **sampling):
        compact_history = {key: value.contiguous() for key, value in history.items()}
        with bounded_memory(model) if device.type == "cuda" else nullcontext():
            return evaluation.sample_suffix(
                model, condition, compact_history, length, schedule, **sampling,
                amp_enabled=precision.amp_enabled, amp_dtype=precision.autocast_dtype,
            )

    with torch.inference_mode():
        fields = collect_template_fields(args, evaluation, checkpoint, device,
                                         rolling_sampler=sample_window, canonical_longitude=True)
    fields["run"].update(checkpoint_sha256=checkpoint_hash.hexdigest(), precision=precision.as_dict())
    write_outputs(fields, directory, args.seed)
    print(f"Generated {len(fields['time_unix'])} frames ({precision.effective}) in {directory}", flush=True)


if __name__ == "__main__":
    main()
