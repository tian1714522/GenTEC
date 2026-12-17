"""Independent grid-template generation.

WAM/IPE state arrays supply only shape metadata. Coordinates come from NetCDF
or independent files; drivers come from OMNI or explicit external parameters.
State values and template dates are excluded. No reference field is built.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from geospace_sources import prepare_remote_templates, read_netcdf_template, read_omni_drivers


COORDINATES = ("ipe_lat", "ipe_lon", "ipe_alt", "wam_lat", "wam_lon", "wam_height")
DRIVERS = ("f107", "sunspot_rz", "kp_x10", "ap", "dst", "ae", "bz_gsm",
           "by_gsm", "flow_speed", "proton_density", "flow_pressure", "electric_field")
MODEL_CONDITIONS = ("lat_deg", "lon_deg", "ipe_alt_m", "wam_height_m", "time_hours",
                    "utc_hour", "time_unix", "omni_scalars", "omni_scalar_mask",
                    "omni_seq", "omni_seq_mask")


def _read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def _state_shape(path, channels):
    # mmap reads the header without inspecting any physical-state values.
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    shape = tuple(array.shape)
    if array.dtype.kind not in "fiu" or len(shape) != 4 or shape[0] != channels or min(shape) < 1:
        raise ValueError(f"{path}: expected numeric [{channels},Z,Y,X], got {shape}")
    del array
    return shape


def load_template_grid(args):
    """Read explicit coordinates and align WAM height to the native IPE grid."""
    dataset = importlib.import_module("dataset_curr")
    shapes, embedded, embedded_sources, embedded_units = {}, {}, {}, {}
    for branch, channels in (("wam", 7), ("ipe", 10)):
        path = getattr(args, branch + "_template")
        if Path(path).suffix.lower() in (".nc", ".nc4"):
            shapes[branch], coordinates, sources, embedded_units[branch] = read_netcdf_template(path, branch)
            embedded.update(coordinates)
            embedded_sources.update(sources)
        else:
            shapes[branch] = _state_shape(path, channels)
    config = _read_json(args.coor_json) if args.coor_json is not None else {}
    unit_keys = {"ipe_altitude_unit", "wam_height_unit"}
    if set(config) - set(COORDINATES) - unit_keys:
        raise ValueError("Unknown coor_json keys; use the six coordinate names and explicit height units")
    values, paths, source_units = {}, {}, {}
    for key in COORDINATES:
        supplied = getattr(args, key)
        if supplied is not None:
            path = Path(supplied)
        elif key in config:
            path = Path(config[key])
            if not path.is_absolute():
                path = args.coor_json.parent / path
        elif key in embedded:
            values[key] = embedded[key]
            paths[key] = embedded_sources[key]["path"]
            if key in ("ipe_alt", "wam_height"):
                source_units[key] = embedded_units[key.split("_")[0]]
            continue
        else:
            raise ValueError(f"Missing independent coordinate {key}; supply --coor_json or --{key}")
        paths[key] = str(path.resolve())
        values[key] = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if not np.isfinite(values[key]).all():
            raise ValueError(f"Nonfinite coordinates in {path}")
    for key, value in values.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key} coordinates: {paths[key]}")
    for branch in ("ipe", "wam"):
        _, z, y, x = shapes[branch]
        expected = {f"{branch}_lat": (y,), f"{branch}_lon": (x,)}
        expected.update({"ipe_alt": (z,)} if branch == "ipe" else {"wam_height": (z, y, x)})
        for key, shape in expected.items():
            if values[key].shape != shape:
                raise ValueError(f"{key}: expected {shape} from state header, got {values[key].shape}")
        if np.any(np.abs(values[f"{branch}_lat"]) > 90):
            raise ValueError(f"{branch}_lat must be in degrees within [-90,90]")
    units = {key: getattr(args, key) or config.get(key, source_units.get(coordinate, "m"))
             for key, coordinate in (("ipe_altitude_unit", "ipe_alt"), ("wam_height_unit", "wam_height"))}
    if any(unit not in ("m", "km") for unit in units.values()):
        raise ValueError("Coordinate height units must be m or km; supply explicit units if NetCDF metadata are missing")
    altitude = values["ipe_alt"] * (1000.0 if units["ipe_altitude_unit"] == "km" else 1.0)
    height = values["wam_height"] * (1000.0 if units["wam_height_unit"] == "km" else 1.0)
    if max(np.max(np.abs(altitude)), np.max(np.abs(height))) > 2e7:
        raise ValueError("Template height exceeds 20,000 km; check the explicit coordinate height units")
    altitude, _ = dataset._ensure_increasing(altitude, [], -1, "ipe_alt_m")
    lat, _ = dataset._ensure_increasing(values["ipe_lat"], [], -1, "ipe_lat")
    lon, _ = dataset._ensure_increasing(values["ipe_lon"], [], -1, "ipe_lon")
    lon, _ = dataset._drop_duplicate_lon(lon, [])
    wam_lat, [height] = dataset._ensure_increasing(values["wam_lat"], [height], -2, "wam_lat")
    wam_lon, [height] = dataset._ensure_increasing(values["wam_lon"], [height], -1, "wam_lon")
    wam_lon, [height] = dataset._drop_duplicate_lon(wam_lon, [height])
    # Match native horizontal crop/interpolation, using coordinates only.
    crop = [args.local_lat_min, args.local_lat_max, args.local_lon_min, args.local_lon_max]
    if any(value is not None for value in crop):
        if not all(value is not None and np.isfinite(value) for value in crop):
            raise ValueError("Template cropping requires all four finite local_lat/lon limits")
        same_grid = dataset.same_latlon(wam_lat, wam_lon, lat, lon)
        yi = dataset._local_lat_indices(lat, args.local_lat_min, args.local_lat_max)
        xi, local_lon = dataset._local_lon_indices_and_values(lon, args.local_lon_min, args.local_lon_max)
        lat, lon = lat[yi], local_lon
        if same_grid:
            height = dataset._crop_last2_by_indices(height, yi, xi)
            wam_lat, wam_lon = lat.copy(), lon.copy()
    interpolated = not dataset.same_latlon(wam_lat, wam_lon, lat, lon)
    if interpolated:
        height = dataset.interpolate_last2(height, wam_lat, wam_lon, lat, lon)
    if not np.isfinite(height).all():
        raise ValueError("Nonfinite WAM height after interpolation to the IPE grid")
    return {
        "latitude": lat, "longitude": lon, "altitude": altitude, "wam_height_m": height,
        "provenance": {
            "state_headers": {key: {"path": str(Path(getattr(args, key + "_template")).resolve()),
                                     "shape_czyx": list(shape)} for key, shape in shapes.items()},
            "coordinate_files": paths, "coordinate_units": units,
            "downloads": getattr(args, "download_sources", {}),
            "state_values_used": False, "template_dates_used": False,
            "wam_height_interpolated_to_ipe": interpolated,
            "wam_height_time_mode": "single coordinate template repeated over generated time",
        },
    }


def external_timeline(args):
    start = datetime.fromisoformat(args.test_start.replace("Z", "+00:00"))
    if start.tzinfo is None:
        raise ValueError("start_time/test_start needs a timezone, e.g. 2026-03-01T00:00:00Z")
    count = (args.history_frames + args.max_windows * args.suffix_len if args.backend == "rolling"
             else args.max_windows * args.window_size)
    return start.timestamp() + np.arange(count, dtype=np.float64) * (args.cadence_hours * 3600)


def load_external_drivers(args, frame_count):
    values, provenance = {}, {"kind": "explicit external parameters", "lag_days": 0.0}
    if args.omni_csv_path:
        times = external_timeline(args)
        if len(times) != frame_count:
            raise ValueError("OMNI frame count must match the external timeline")
        if args.backend == "rolling" and args.omni_mode == "fixed":
            times = np.full(frame_count, times[0])
        values, provenance = read_omni_drivers(args.omni_csv_path, times, args.omni_lag_days)
    overrides = _read_json(args.drivers_json) if args.drivers_json is not None else {}
    if set(overrides) - set(DRIVERS):
        raise ValueError(f"drivers_json keys must be raw physical drivers: {', '.join(DRIVERS)}")
    values.update(overrides)
    provenance["json_overrides"] = {"path": str(args.drivers_json.resolve()), "fields": sorted(overrides)} if args.drivers_json else None
    provenance["constant_overrides"] = {name: getattr(args, name) for name in DRIVERS if getattr(args, name) is not None}
    result = {}
    for name in DRIVERS:
        supplied = getattr(args, name)
        value = supplied if supplied is not None else values.get(name)
        if value is None:
            raise ValueError(f"Missing external driver {name}; supply --drivers_json or --{name}")
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 0:
            array = np.full(frame_count, array.item(), dtype=np.float32)
        if array.shape != (frame_count,):
            raise ValueError(f"{name} must be a finite number or a list of {frame_count} frame values")
        if not np.isfinite(array).all():
            raise ValueError(f"Missing/nonfinite {name} for {int((~np.isfinite(array)).sum())} frames; choose a covered OMNI interval or override this driver")
        if np.any((np.abs(array) > 1e30) | (array == 99999) | (array == 9999) | (array == 999.9)):
            raise ValueError(f"{name} contains a native missing-value sentinel")
        if args.backend == "rolling" and args.omni_mode == "fixed":
            array = np.full(frame_count, array[0], dtype=np.float32)
        result[name] = array
    provenance["rolling_mode"] = args.omni_mode if args.backend == "rolling" else None
    args.driver_provenance = provenance
    return result


def prepare_template_inputs(args):
    prepare_remote_templates(args)
    grid = load_template_grid(args)
    times = external_timeline(args)
    drivers = load_external_drivers(args, len(times))
    return grid, times, drivers


def build_external_conditions(grid, times, drivers, train, device, rolling=False):
    """Use native calendar/driver normalization, then whitelist model inputs."""
    dates = [datetime.fromtimestamp(float(value), timezone.utc) for value in times]
    hours = np.asarray([date.hour + date.minute / 60 + date.second / 3600 + date.microsecond / 3.6e9
                        for date in dates], dtype=np.float32)
    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=device)
    cond = {
        "lat_deg": tensor(grid["latitude"])[None], "lon_deg": tensor(grid["longitude"])[None],
        "ipe_alt_m": tensor(grid["altitude"])[None],
        "wam_height_m": tensor(grid["wam_height_m"])[None, None].expand(1, len(times), -1, -1, -1),
        "time_hours": tensor((times - times[0]) / 3600)[None], "utc_hour": tensor(hours)[None],
        "time_unix": tensor(times, torch.float64)[None],
        "year": tensor([np.mean([date.year for date in dates])]),
        "day": tensor([np.mean([date.timetuple().tm_yday for date in dates])]),
        "hour": tensor([hours.mean()]),
    }
    if rolling:
        cond["hour"] = tensor([importlib.import_module("dataset_curr")._circular_hour(dates)])
    for name, value in drivers.items():
        cond[name] = tensor(value)[None]
    train.build_omni_model_inputs(cond, batch_size=1)
    return {key: cond[key] for key in MODEL_CONDITIONS}


@torch.no_grad()
def collect_template_fields(args, evaluation, checkpoint, device, *, rolling_sampler=None,
                            canonical_longitude=False):
    train = evaluation.rolling_train if args.backend == "rolling" else evaluation.rev_train
    grid, times, drivers = prepare_template_inputs(args)
    if canonical_longitude:
        raw_lon = np.asarray(grid["longitude"], dtype=np.float64)
        east_lon = np.remainder(raw_lon, 360.0)
        west = (args.local_lon_min or 0.0) % 360.0
        east_lon[east_lon < west] += 360.0
        order = np.argsort(east_lon)
        longitude = east_lon[order]
        if np.any(np.diff(longitude) <= 0):
            raise ValueError("Repeated longitude nodes after canonicalization")
        grid["longitude"] = longitude
        grid["wam_height_m"] = grid["wam_height_m"][..., order]
        grid["provenance"]["longitude_axis_before_generation"] = {
            "raw_longitude_deg": raw_lon.tolist(),
            "canonical_longitude_deg": longitude.tolist(),
            "permutation": order.tolist(),
        }
    model = (evaluation.load_model(checkpoint, device) if args.backend == "rolling"
             else train.build_model_from_sample({}).to(device))
    if args.backend == "revision3":
        model.load_state_dict(checkpoint["model"], strict=True)
    if model.cfg.cond_voxel_wam_channels or model.cfg.cond_voxel_ipe_channels:
        raise ValueError("Template generation requires the current model without extra voxel conditions")
    model.eval()
    schedule = evaluation.build_linear_schedule(args.timesteps, args.beta_start, args.beta_end).to(device)
    scaler = evaluation.StateScaler()
    z_wam, y, x = grid["wam_height_m"].shape
    spatial = {"wam": (7, z_wam, y, x), "ipe": (10, len(grid["altitude"]), y, x)}
    history = {key: torch.empty(1, shape[0], 0, *shape[1:], device=device) for key, shape in spatial.items()}
    train.set_seed(args.seed)
    generated, records, boundaries, segments = [], [], [], []
    offset = 0
    for index in range(args.max_windows):
        start = index * (args.suffix_len if args.backend == "rolling" else args.window_size)
        stop = start + args.window_size
        cond = build_external_conditions(grid, times[start:stop],
                {key: value[start:stop] for key, value in drivers.items()}, train, device,
                rolling=args.backend == "rolling")
        if args.backend == "revision3":
            prediction = evaluation.ddim_sample(
                model, cond, device, (1, 7, args.window_size, z_wam, y, x),
                (1, 10, args.window_size, len(grid["altitude"]), y, x), schedule,
                args.prediction_type, args.ddim_steps, args.eta, args.seed + offset, initial_stats=None,
            )
            length, history_length = args.window_size, 0
            segments.append(offset)
        else:
            history_length = history["ipe"].shape[2]
            length = args.window_size if index == 0 else args.suffix_len
            sampler = rolling_sampler or evaluation.sample_suffix
            prediction = sampler(
                model, cond, history, length, schedule, num_steps=args.ddim_steps,
                prediction_type=args.prediction_type, eta=args.eta,
            )
            if args.history_frames:
                history = {key: torch.cat([history[key], prediction[key]], dim=2)[:, :, -args.history_frames:].detach()
                           for key in history}
            if index == 0:
                segments.append(0)
        physical = scaler.to_physical_space(prediction)
        if not all(torch.isfinite(value).all().item() for value in physical.values()):
            raise FloatingPointError(f"Nonfinite generated state at window {index}")
        generated.append(physical["ipe"][:, :5].sum(dim=1)[0].float().cpu().numpy())
        if index:
            boundaries.append(offset)
        records.append({"window_index": index, "output_start": offset, "num_new_frames": length,
                        "history_frames": history_length, "reset_history": index == 0 or args.backend == "revision3",
                        "first_new_time_unix": float(times[offset]),
                        "last_new_time_unix": float(times[offset + length - 1])})
        offset += length
        del prediction, physical, cond
        print(f"{args.backend} template window={index + 1}, total_frames={offset}", flush=True)
    initialization = {"mode": "pure_noise", "uses_target_date_truth": False}
    history_source = "generated" if args.backend == "rolling" else "none; independently generated windows"
    fields = {key: grid[key] for key in ("latitude", "longitude", "altitude")}
    fields.update(generated_ne=np.concatenate(generated), time_unix=times, boundary_indices=boundaries,
                  segment_starts=segments, window_records=records, initialization=initialization,
                  history_source=history_source, cadence_hours=args.cadence_hours,
                  geometry_source=grid["provenance"], reference_used=False)
    fields["run"] = {
        "backend": args.backend, "backend_source": str(Path(evaluation.__file__).resolve()),
        "input_mode": "template", "checkpoint": str(args.checkpoint.resolve()), "device": str(device),
        "settings": vars(args).copy(), "saved_config": checkpoint.get("config", {}),
        "model_config": asdict(model.cfg), "state_scaler": asdict(scaler),
        "initialization": initialization, "history_source": history_source,
        "geometry_source": grid["provenance"], "reference_used": False,
        "gim_is_model_condition": False, "gim_loaded_for_plot": False,
        "driver_source": args.driver_provenance,
        "effective_drivers": drivers, "time_unix": times,
        "model_condition_keys": list(MODEL_CONDITIONS),
    }
    return fields
