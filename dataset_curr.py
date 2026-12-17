# -*- coding: utf-8 -*-
"""
Dataset for GNSS-GIM constrained WAM-IPE learning.

Key idea implemented here:
    IGS-GIM is NOT treated as a 3-D electron-density label.
    GIM is treated as a column-integrated GNSS observation operator.

For each WAM/IPE temporal window, the dataset:
    1) reads WAM and IPE .npy files exported from NetCDF;
    2) keeps the IPE horizontal grid as the target grid;
    3) interpolates WAM horizontally to the IPE grid if necessary;
    4) interpolates GIM VTEC spatially and temporally to the same grid/time;
    5) analytically applies a GIM-consistent column correction to the IPE ion densities;
    6) builds the GIM-decomposition prior from the selected IPE state at each frame;
    7) returns the corrected IPE target and the decomposition prior.

Expected IPE files:
    ipe_data_dir/<stem>_ipe.npy               shape [10, Zi, Y, X]
    ipe_coord_dir/<stem>_ipe_lat.npy          shape [Y]
    ipe_coord_dir/<stem>_ipe_lon.npy          shape [X]
    ipe_coord_dir/<stem>_ipe_alt_m.npy        shape [Zi]

Expected WAM files:
    wam_data_dir/<stem>_wam.npy               shape [7, Zw, Y, X]
    wam_coord_dir/<stem>_wam_lat.npy          shape [Y]
    wam_coord_dir/<stem>_wam_lon.npy          shape [X]
    wam_coord_dir/<stem>_wam_height_m.npy     shape [Zw, Y, X]

Expected GIM folders:
    gim_root_dir/YYYY-MM-DD/vtec.npy          shape [Tg, Yg, Xg], unit TECU
    gim_root_dir/YYYY-MM-DD/coords/lat.npy
    gim_root_dir/YYYY-MM-DD/coords/lon.npy
    gim_root_dir/YYYY-MM-DD/coords/time_unix.npy  optional

OMNI CSV is optional. If unavailable or columns are missing, defaults are used.
"""
from __future__ import annotations
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple
import math
import re
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    from scipy.interpolate import RegularGridInterpolator
except ImportError as exc:
    raise ImportError("dataset.py requires scipy. Install it with: pip install scipy") from exc

from occultation import load_ionprf_profiles


PairMode = Literal["stem", "sorted"]

WAM_NAMES = [
    "temp_neutral", "O_Density", "O2_Density", "N2_Density",
    "u_neutral", "v_neutral", "w_neutral",
]

IPE_NAMES = [
    "O_plus_density", "H_plus_density", "He_plus_density", "N_plus_density", "N2_plus_density",
    "ion_temperature", "electron_temperature",
    "eastward_exb_velocity", "northward_exb_velocity", "upward_exb_velocity",
]

OMNI_SCALARS_RAW = ["f107", "sunspot_rz", "kp_x10", "ap", "dst", "ae", "year", "day", "hour"]
OMNI_SEQ = ["bz_gsm", "by_gsm", "flow_speed", "proton_density", "flow_pressure", "electric_field"]

OMNI_DEFAULTS = {
    "f107": 120.0,
    "sunspot_rz": 50.0,
    "kp_x10": 20.0,
    "ap": 12.0,
    "dst": 0.0,
    "ae": 200.0,
    "year": 2020.0,
    "day": 180.0,
    "hour": 12.0,
    "bz_gsm": 0.0,
    "by_gsm": 0.0,
    "flow_speed": 400.0,
    "proton_density": 5.0,
    "flow_pressure": 2.0,
    "electric_field": 1.0,
}


@dataclass(frozen=True)
class WamIpePair:
    stem: str
    ipe_data: Path
    wam_data: Path
    ipe_lat: Path
    ipe_lon: Path
    ipe_alt: Path
    wam_lat: Path
    wam_lon: Path
    wam_height: Path
    timestamp: datetime


@dataclass
class GIMCoupledDatasetConfig:
    ipe_data_dir: str
    ipe_coord_dir: str
    wam_data_dir: str
    wam_coord_dir: str
    gim_root_dir: Optional[str] = None
    omni_csv_path: Optional[str] = None

    pair_mode: PairMode = "stem"
    ipe_pattern: str = "*_ipe.npy"
    wam_pattern: str = "*_wam.npy"

    window_size: int = 1
    stride: int = 1
    cadence_hours: float = 1.0

    # Used if timestamps cannot be parsed from file names.
    fallback_start_datetime: str = "2026-01-01T00:00:00Z"

    # GIM coupling options.
    use_gim: bool = True
    apply_gim_column_correction: bool = True
    column_scale_min: float = 0.05
    column_scale_max: float = 20.0

    # Local horizontal crop.
    # If all four values are None, use the full global grid.
    local_lat_min: Optional[float] = None
    local_lat_max: Optional[float] = None
    local_lon_min: Optional[float] = None
    local_lon_max: Optional[float] = None

    start_datetime: Optional[str] = None
    end_datetime: Optional[str] = None

    # Horizontal interpolation.
    target_grid: Literal["ipe"] = "ipe"

    # Numerical safety.
    fix_nonfinite: bool = True
    fill_abs_threshold: float = 1.0e30
    replace_nan_with_median: bool = True
    drop_duplicate_lon: bool = True

    # OMNI.
    use_omni: bool = True
    omni_time_column: Optional[str] = None
    # OMNI lead time in days.  Set to 1.0 so the model conditions on the
    # previous day's OMNI instead of the current window's OMNI.
    omni_lag_days: float = 1.0

    # GIM explicit-decomposition prior.
    # previous_corrected selects GIM-corrected IPE; current_raw selects raw IPE.
    gim_decomp_prior_source: Literal["previous_corrected", "current_raw"] = "current_raw"
    gim_decomp_prior_noise_std: float = 0.03
    # Use temporally coherent noise by default. Independent per-frame noise is
    # strongly amplified by electron-continuity terms through dNe/dt.
    gim_decomp_prior_noise_mode: Literal["temporal_constant", "independent"] = "temporal_constant"
    gim_decomp_prior_density_floor: float = 1.0

    # Return options.
    include_history: bool = False
    history_lag: Optional[int] = None
    return_torch: bool = True
    verbose: bool = True
    frame_cache_max_frames: int = 32  # Per DataLoader worker; cached frames are read-only.
    frame_cache_max_gb: float = 0.25  # Also bound bytes as the spatial region grows.
    ionprf_root: Optional[str] = None  # COSMIC-2 archives for peak supervision during training.


# -----------------------------------------------------------------------------
# File/date utilities
# -----------------------------------------------------------------------------


def _natural_key(s: str) -> List[Any]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


def _strip_suffix(stem: str, suffix: str) -> str:
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def _load_float32(path: Path) -> np.ndarray:
    return np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)

def _in_time_range(ts, start, end):
    if start is not None and ts < start:
        return False
    if end is not None and ts > end:
        return False
    return True

def parse_datetime_from_string(text: str) -> Optional[datetime]:
    """Parse common datetime patterns from WAM/IPE/GIM file names."""
    s = str(text)
    # YYYYMMDD_HHMMSS, e.g. 20260102_000000
    m = re.search(r"(20\d{2})(\d{2})(\d{2})[_\-]?(\d{2})(\d{2})(\d{2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6))
        try:
            return datetime(y, mo, d, hh, mm, ss, tzinfo=timezone.utc)
        except ValueError:
            pass
    # YYYY-MM-DD[_T-]HH optional
    m = re.search(r"(20\d{2})[-_](\d{2})[-_](\d{2})(?:[T_\-]?(\d{2})(?:[:_\-]?(\d{2}))?)?", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) is not None else 0
        mm = int(m.group(5)) if m.group(5) is not None else 0
        try:
            return datetime(y, mo, d, hh, mm, tzinfo=timezone.utc)
        except ValueError:
            pass

    # YYYYMMDDHH or YYYYMMDD
    m = re.search(r"(20\d{2})(\d{2})(\d{2})(\d{2})?", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) is not None else 0
        try:
            return datetime(y, mo, d, hh, tzinfo=timezone.utc)
        except ValueError:
            pass

    # IGS long product: YYYYDDDHHMM, e.g. 20260100000 means 2026 DOY 010 00:00
    m = re.search(r"(20\d{2})(\d{3})(\d{4})", s)
    if m:
        year = int(m.group(1))
        doy = int(m.group(2))
        hhmm = m.group(3)
        hh = int(hhmm[:2])
        mm = int(hhmm[2:])
        return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, hours=hh, minutes=mm)

    # Short IONEX filename: igsg0100.26i -> 2026 DOY 010
    m = re.search(r"[a-zA-Z]{4}(\d{3})0\.(\d{2})i", s)
    if m:
        doy = int(m.group(1))
        yy = int(m.group(2))
        year = 2000 + yy if yy < 80 else 1900 + yy
        return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1)

    return None


def _parse_fallback_start(s: str) -> datetime:
    x = s.replace("Z", "+00:00")
    dt = datetime.fromisoformat(x)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _list_required(folder: Path, pattern: str) -> List[Path]:
    # Recursively scan all date subfolders.
    files = sorted(
        folder.rglob(pattern),
        key=lambda p: (
            parse_datetime_from_string(p.name) or datetime.max.replace(tzinfo=timezone.utc),
            _natural_key(p.name),
        ),
    )
    if not files:
        raise FileNotFoundError(f"No files matched recursively under {folder} with pattern {pattern}")
    return files


def discover_pairs(cfg: GIMCoupledDatasetConfig) -> List[WamIpePair]:
    ipe_data_dir = Path(cfg.ipe_data_dir)
    ipe_coord_dir = Path(cfg.ipe_coord_dir)
    wam_data_dir = Path(cfg.wam_data_dir)
    wam_coord_dir = Path(cfg.wam_coord_dir)

    start_dt = parse_datetime_from_string(cfg.start_datetime) if cfg.start_datetime else None
    end_dt = parse_datetime_from_string(cfg.end_datetime) if cfg.end_datetime else None

    all_ipe = _list_required(ipe_data_dir, cfg.ipe_pattern)

    ipe_files = []
    for p in all_ipe:
        ts = parse_datetime_from_string(p.name)
        if ts is None:
            continue
        if _in_time_range(ts, start_dt, end_dt):
            ipe_files.append(p)

    all_wam = _list_required(wam_data_dir, cfg.wam_pattern)

    wam_files = []
    for p in all_wam:
        ts = parse_datetime_from_string(p.name)
        if ts is None:
            continue
        if _in_time_range(ts, start_dt, end_dt):
            wam_files.append(p)

    if cfg.pair_mode == "stem":
        ipe_by_stem = {_strip_suffix(p.stem, "_ipe"): p for p in ipe_files}
        wam_by_stem = {_strip_suffix(p.stem, "_wam"): p for p in wam_files}

        common = sorted(
            set(ipe_by_stem) & set(wam_by_stem),
            key=lambda s: (
                parse_datetime_from_string(s) or datetime.max.replace(tzinfo=timezone.utc),
                _natural_key(s),
            ),
        )

        if not common:
            raise RuntimeError("No WAM/IPE files could be paired by stem. Try pair_mode='sorted'.")

        triples = [(stem, ipe_by_stem[stem], wam_by_stem[stem]) for stem in common]


    else:

        # Pair by parsed timestamp instead of requiring equal file counts.

        # This safely handles missing extra WAM/IPE files.

        ipe_by_time = {}

        wam_by_time = {}

        for p in ipe_files:

            ts = parse_datetime_from_string(p.name)

            if ts is None:
                raise RuntimeError(f"Cannot parse timestamp from IPE file name: {p.name}")

            ipe_by_time[ts] = p

        for p in wam_files:

            ts = parse_datetime_from_string(p.name)

            if ts is None:
                raise RuntimeError(f"Cannot parse timestamp from WAM file name: {p.name}")

            wam_by_time[ts] = p

        common_times = sorted(set(ipe_by_time.keys()) & set(wam_by_time.keys()))

        missing_ipe_times = sorted(set(wam_by_time.keys()) - set(ipe_by_time.keys()))

        missing_wam_times = sorted(set(ipe_by_time.keys()) - set(wam_by_time.keys()))

        if missing_ipe_times:
            print(f"[warn] WAM has {len(missing_ipe_times)} timestamps without matching IPE. They will be skipped.")

            print("       first few:", [t.isoformat() for t in missing_ipe_times[:5]])

        if missing_wam_times:
            print(f"[warn] IPE has {len(missing_wam_times)} timestamps without matching WAM. They will be skipped.")

            print("       first few:", [t.isoformat() for t in missing_wam_times[:5]])

        if not common_times:
            raise RuntimeError("No common timestamps between IPE and WAM files.")

        triples = []

        for ts in common_times:
            ipe_path = ipe_by_time[ts]

            wam_path = wam_by_time[ts]

            stem = _strip_suffix(ipe_path.stem, "_ipe")

            triples.append((stem, ipe_path, wam_path))

    fallback = _parse_fallback_start(cfg.fallback_start_datetime)
    out: List[WamIpePair] = []

    for k, (stem, ipe_path, wam_path) in enumerate(triples):
        ipe_stem = _strip_suffix(ipe_path.stem, "_ipe")
        wam_stem = _strip_suffix(wam_path.stem, "_wam")

        timestamp = parse_datetime_from_string(stem) or parse_datetime_from_string(ipe_path.name)
        if timestamp is None:
            timestamp = fallback + timedelta(hours=k * cfg.cadence_hours)

        ipe_rel_parent = ipe_path.parent.relative_to(ipe_data_dir)
        wam_rel_parent = wam_path.parent.relative_to(wam_data_dir)

        pair = WamIpePair(
            stem=stem,
            ipe_data=ipe_path,
            wam_data=wam_path,
            ipe_lat=_coord_path(ipe_coord_dir, ipe_rel_parent, f"{ipe_stem}_ipe_lat.npy"),
            ipe_lon=_coord_path(ipe_coord_dir, ipe_rel_parent, f"{ipe_stem}_ipe_lon.npy"),
            ipe_alt=_coord_path(ipe_coord_dir, ipe_rel_parent, f"{ipe_stem}_ipe_alt_m.npy"),
            wam_lat=_coord_path(wam_coord_dir, wam_rel_parent, f"{wam_stem}_wam_lat.npy"),
            wam_lon=_coord_path(wam_coord_dir, wam_rel_parent, f"{wam_stem}_wam_lon.npy"),
            wam_height=_coord_path(wam_coord_dir, wam_rel_parent, f"{wam_stem}_wam_height_m.npy"),
            timestamp=timestamp,
        )

        missing = [
            p for p in [
                pair.ipe_lat,
                pair.ipe_lon,
                pair.ipe_alt,
                pair.wam_lat,
                pair.wam_lon,
                pair.wam_height,
            ]
            if not p.exists()
        ]

        if missing:
            raise FileNotFoundError(f"Missing coordinate files for {stem}: {missing}")

        out.append(pair)

    out = sorted(out, key=lambda p: p.timestamp)
    return out

def _coord_path(coord_root: Path, rel_parent: Path, filename: str) -> Path:
    """
    Prefer:
        coord_root / date_folder / filename

    Fall back:
        coord_root / filename
    """
    p1 = coord_root / rel_parent / filename
    if p1.exists():
        return p1

    return coord_root / filename

# -----------------------------------------------------------------------------
# Coordinate/interpolation utilities
# -----------------------------------------------------------------------------


def _fix_nonfinite(arr: np.ndarray, name: str, threshold: float = 1.0e30) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    bad = (~np.isfinite(arr)) | (np.abs(arr) > threshold)
    if not np.any(bad):
        return arr
    good = arr[~bad]
    if good.size == 0:
        raise ValueError(f"All values are invalid in {name}")
    fill = np.nanmedian(good).astype(np.float32)
    out = arr.copy()
    out[bad] = fill
    print(f"[warn] replaced {bad.sum()} invalid values in {name} with median={float(fill):.4g}")
    return out


def _finite_ratio(arr: np.ndarray) -> float:
    arr = np.asarray(arr)
    return float(np.isfinite(arr).mean()) if arr.size else 0.0


def _fill_nonfinite_with_ref(arr: np.ndarray, ref: np.ndarray, name: str) -> np.ndarray:
    """Fill non-finite values in arr using ref; if arr is all invalid, return ref."""
    arr = np.asarray(arr, dtype=np.float32)
    ref = np.asarray(ref, dtype=np.float32)
    if np.isfinite(arr).all():
        return arr
    if (not np.isfinite(arr).any()) or _finite_ratio(arr) < 0.5:
        print(f"[warn] {name} is invalid or mostly NaN (finite_ratio={_finite_ratio(arr):.4f}); using reference fallback.")
        return ref.astype(np.float32)
    out = arr.copy()
    bad = ~np.isfinite(out)
    # Broadcast ref if needed; otherwise use median of finite arr.
    if ref.shape == out.shape:
        out[bad] = ref[bad]
    else:
        med = np.nanmedian(out[np.isfinite(out)]).astype(np.float32)
        out[bad] = med
    print(f"[warn] filled {int(bad.sum())} non-finite values in {name}")
    return out.astype(np.float32)


def _assert_all_finite_sample(sample: Dict[str, Any]) -> None:
    for k, v in sample.items():
        if isinstance(v, np.ndarray) and v.dtype.kind in {"f", "i", "u"}:
            if not np.isfinite(v).all():
                bad = int(v.size - np.isfinite(v).sum())
                raise ValueError(
                    f"Non-finite values remain in sample[{k}], shape={v.shape}, "
                    f"bad={bad}, finite_ratio={_finite_ratio(v):.6f}"
                )


def _ensure_increasing(coord: np.ndarray, arrays: Sequence[np.ndarray], axis: int, name: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    coord = np.asarray(coord, dtype=np.float32)
    diffs = np.diff(coord)
    if np.all(diffs > 0):
        return coord, list(arrays)
    if np.all(diffs < 0):
        arrays2 = [np.flip(a, axis=axis).copy() for a in arrays]
        return coord[::-1].copy(), arrays2
    raise ValueError(f"{name} is not monotonic; min diff={diffs.min()}, max diff={diffs.max()}")


def _drop_duplicate_lon(lon: np.ndarray, arrays: Sequence[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
    # Handles [0,...,360] or [-180,...,180] duplicate periodic endpoint.
    if lon.size >= 2 and np.isclose(((lon[-1] - lon[0]) % 360.0), 0.0, atol=1e-5):
        return lon[:-1].copy(), [a[..., :-1].copy() for a in arrays]
    return lon, list(arrays)


def lon_to_360(lon: np.ndarray) -> np.ndarray:
    return np.mod(np.asarray(lon, dtype=np.float32), 360.0)

def _has_local_crop(cfg: GIMCoupledDatasetConfig) -> bool:
    return (
        cfg.local_lat_min is not None
        and cfg.local_lat_max is not None
        and cfg.local_lon_min is not None
        and cfg.local_lon_max is not None
    )


def _local_lat_indices(lat: np.ndarray, lat_min: float, lat_max: float) -> np.ndarray:
    lat = np.asarray(lat, dtype=np.float32)
    lo = min(float(lat_min), float(lat_max))
    hi = max(float(lat_min), float(lat_max))
    idx = np.where((lat >= lo) & (lat <= hi))[0]
    if idx.size == 0:
        raise ValueError(f"No latitude points inside [{lo}, {hi}]")
    return idx


def _local_lon_indices_and_values(
    lon: np.ndarray,
    lon_min: float,
    lon_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return longitude indices and longitude values for a local region.

    Supports both normal ranges, e.g. [100, 150],
    and wrapped ranges, e.g. [350, 20].

    For wrapped ranges, returned longitude values are unwrapped
    to remain monotonic, e.g. [350, ..., 360, ..., 380].
    """
    lon = np.asarray(lon, dtype=np.float32)
    lon360 = lon_to_360(lon)

    lo = float(lon_min) % 360.0
    hi = float(lon_max) % 360.0

    if lo <= hi:
        idx = np.where((lon360 >= lo) & (lon360 <= hi))[0]
        lon_out = lon[idx].astype(np.float32)
    else:
        # Region crosses the 0-degree meridian.
        mask = (lon360 >= lo) | (lon360 <= hi)
        idx = np.where(mask)[0]

        # Reorder so that the local longitude axis is continuous:
        # lo, ..., 360, ..., hi+360.
        order = np.argsort((lon360[idx] - lo) % 360.0)
        idx = idx[order]

        lon_out = lon360[idx].astype(np.float32)
        lon_out = np.where(lon_out < lo, lon_out + 360.0, lon_out).astype(np.float32)

    if idx.size == 0:
        raise ValueError(f"No longitude points inside [{lon_min}, {lon_max}]")

    return idx, lon_out


def _crop_last2_by_indices(
    data: np.ndarray,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
) -> np.ndarray:
    """
    Crop arrays whose last two dimensions are [Y, X].
    Works for:
        IPE:        [10, Z, Y, X]
        WAM:        [7, Z, Y, X]
        WAM height: [Z, Y, X]
        GIM-like:   [..., Y, X]
    """
    out = np.take(data, lat_idx, axis=-2)
    out = np.take(out, lon_idx, axis=-1)
    return out.astype(np.float32, copy=False)

def same_latlon(src_lat: np.ndarray, src_lon: np.ndarray, dst_lat: np.ndarray, dst_lon: np.ndarray) -> bool:
    if src_lat.shape != dst_lat.shape or src_lon.shape != dst_lon.shape:
        return False
    return np.allclose(src_lat, dst_lat, atol=1e-5, rtol=0) and np.allclose(lon_to_360(src_lon), lon_to_360(dst_lon), atol=1e-5, rtol=0)


def _prepare_grid(data: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare (...,Y,X) data for periodic lon interpolation."""
    lat = np.asarray(lat, dtype=np.float32)
    lon = lon_to_360(lon)
    data = np.asarray(data)

    lat_order = np.argsort(lat)
    lon_order = np.argsort(lon)
    lat_s = lat[lat_order]
    lon_s = lon[lon_order]
    data_s = np.take(data, lat_order, axis=-2)
    data_s = np.take(data_s, lon_order, axis=-1)

    # Remove duplicated longitudes after normalization.
    rounded = np.round(lon_s, 8)
    _, unique_idx = np.unique(rounded, return_index=True)
    unique_idx = np.sort(unique_idx)
    lon_u = lon_s[unique_idx]
    data_u = np.take(data_s, unique_idx, axis=-1)

    # Add periodic endpoint.
    lon_ext = np.concatenate([lon_u, [lon_u[0] + 360.0]])
    first = np.take(data_u, [0], axis=-1)
    data_ext = np.concatenate([data_u, first], axis=-1)
    return data_ext.astype(np.float32), lat_s, lon_ext


def interpolate_last2(data: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray, dst_lat: np.ndarray, dst_lon: np.ndarray) -> np.ndarray:
    """Interpolate array with trailing dimensions (...,Y,X)."""
    data = np.asarray(data, dtype=np.float32)
    if same_latlon(src_lat, src_lon, dst_lat, dst_lon):
        return data.astype(np.float32)

    data_ext, lat_s, lon_ext = _prepare_grid(data, src_lat, src_lon)
    dst_lat = np.asarray(dst_lat, dtype=np.float32)
    dst_lon = lon_to_360(dst_lon)
    lon_grid, lat_grid = np.meshgrid(dst_lon, dst_lat)
    points = np.stack([lat_grid.ravel(), lon_grid.ravel()], axis=-1)
    leading = data_ext.shape[:-2]
    flat = data_ext.reshape((-1, data_ext.shape[-2], data_ext.shape[-1]))
    out_flat = []
    for k in range(flat.shape[0]):
        # Use extrapolation instead of NaN filling. This avoids all-NaN GIM maps when
        # target longitudes/latitudes are slightly outside the source grid.
        f = RegularGridInterpolator((lat_s, lon_ext), flat[k], method="linear", bounds_error=False, fill_value=None)
        out_flat.append(f(points).reshape(len(dst_lat), len(dst_lon)))
    out = np.stack(out_flat, axis=0).reshape(*leading, len(dst_lat), len(dst_lon))
    return out.astype(np.float32)


# -----------------------------------------------------------------------------
# GIM utilities
# -----------------------------------------------------------------------------


class GIMCache:
    def __init__(self, root: str | Path, target_lat: np.ndarray, target_lon: np.ndarray):
        self.root = Path(root)
        self.target_lat = target_lat
        self.target_lon = target_lon
        self.cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _date_folder(self, date: datetime) -> Path:
        return self.root / date.strftime("%Y-%m-%d")

    def load_day(self, date: datetime) -> Tuple[np.ndarray, np.ndarray]:
        key = date.strftime("%Y-%m-%d")
        if key in self.cache:
            return self.cache[key]
        folder = self._date_folder(date)
        vtec_path = folder / "vtec.npy"
        if not vtec_path.exists():
            raise FileNotFoundError(f"GIM vtec.npy not found for {key}: {vtec_path}")
        vtec = _load_float32(vtec_path)  # [Tg,Yg,Xg], TECU
        lat = _load_float32(folder / "coords" / "lat.npy")
        lon = _load_float32(folder / "coords" / "lon.npy")
        vtec_i = interpolate_last2(vtec, lat, lon, self.target_lat, self.target_lon)
        # GIM spatial interpolation can generate NaNs if the source/target grids
        # have slightly different coverage. Keep finite local values and leave
        # all-invalid maps to be handled by the IPE-prior fallback in _load_window.
        if not np.isfinite(vtec_i).any():
            print(f"[warn] GIM spatial interpolation for {key} produced all NaN.")
        elif not np.isfinite(vtec_i).all():
            med = np.nanmedian(vtec_i[np.isfinite(vtec_i)]).astype(np.float32)
            bad = ~np.isfinite(vtec_i)
            vtec_i = vtec_i.copy()
            vtec_i[bad] = med
            print(f"[warn] filled {int(bad.sum())} NaNs in interpolated GIM VTEC for {key} with median={float(med):.4g}")
        time_path = folder / "coords" / "time_unix.npy"
        if time_path.exists():
            times = np.load(time_path).astype(np.int64)
        else:
            # Standard IGS-GIM 01D_02H has 13 epochs from 00 to next-day 00.
            start = datetime(date.year, date.month, date.day, tzinfo=timezone.utc).timestamp()
            times = np.array([int(start + 7200 * k) for k in range(vtec_i.shape[0])], dtype=np.int64)
        self.cache[key] = (vtec_i.astype(np.float32), times)
        return self.cache[key]

    def vtec_at_times(self, datetimes: Sequence[datetime]) -> np.ndarray:
        """Return GIM VTEC [T,Y,X] at requested UTC datetimes."""
        outs = []
        for dt in datetimes:
            dt = dt.astimezone(timezone.utc)
            day_vtec, day_times = self.load_day(dt)
            ts = dt.timestamp()
            # If outside current day file range, try previous/next day before clipping.
            if ts < day_times[0] and (self._date_folder(dt - timedelta(days=1)) / "vtec.npy").exists():
                day_vtec, day_times = self.load_day(dt - timedelta(days=1))
            elif ts > day_times[-1] and (self._date_folder(dt + timedelta(days=1)) / "vtec.npy").exists():
                day_vtec, day_times = self.load_day(dt + timedelta(days=1))
            if ts <= day_times[0]:
                outs.append(day_vtec[0])
            elif ts >= day_times[-1]:
                outs.append(day_vtec[-1])
            else:
                hi = int(np.searchsorted(day_times, ts, side="right"))
                lo = hi - 1
                w = (ts - day_times[lo]) / max(float(day_times[hi] - day_times[lo]), 1.0)
                outs.append((1.0 - w) * day_vtec[lo] + w * day_vtec[hi])
        return np.stack(outs, axis=0).astype(np.float32)


# -----------------------------------------------------------------------------
# OMNI utilities
# -----------------------------------------------------------------------------



def _infer_time_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["datetime", "Datetime", "date_time", "timestamp", "Timestamp", "time", "Time", "Date", "date"]:
        if c in df.columns:
            return c
    return None


def _build_datetime(df: pd.DataFrame, time_col: Optional[str]) -> pd.Series:
    if time_col is None:
        time_col = _infer_time_col(df)
    if time_col is not None and time_col in df.columns:
        return pd.to_datetime(df[time_col], utc=True, errors="coerce")
    lower = {c.lower(): c for c in df.columns}
    y = lower.get("year") or lower.get("yyyy")
    doy = lower.get("doy") or lower.get("dayofyear") or lower.get("day_of_year")
    hour = lower.get("hour") or lower.get("hr") or lower.get("hh")
    if y is None or doy is None:
        raise RuntimeError("Cannot infer OMNI datetime. Provide a datetime column or Year/DOY/Hour columns.")
    dts = []
    for _, row in df.iterrows():
        h = int(row[hour]) if hour is not None and pd.notna(row[hour]) else 0
        dts.append(pd.Timestamp(datetime(int(row[y]), 1, 1) + timedelta(days=int(row[doy]) - 1, hours=h), tz="UTC"))
    return pd.Series(dts, index=df.index)


def _canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make common OMNI column names more uniform."""
    rename = {}
    for c in df.columns:
        key = c.strip().lower().replace(" ", "_").replace("-", "_")
        mapping = {
            "f10.7": "f107", "f107": "f107", "f10_7": "f107",
            "rz": "sunspot_rz", "sunspot": "sunspot_rz", "sunspot_rz": "sunspot_rz",
            "kp": "kp_x10", "kp_x10": "kp_x10", "ap": "ap", "dst": "dst", "ae": "ae",
            "bz_gsm": "bz_gsm", "by_gsm": "by_gsm", "flow_speed": "flow_speed",
            "speed": "flow_speed", "proton_density": "proton_density", "np": "proton_density",
            "flow_pressure": "flow_pressure", "pressure": "flow_pressure", "electric_field": "electric_field",
        }
        if key in mapping:
            rename[c] = mapping[key]
    return df.rename(columns=rename)


class OmniTable:
    def __init__(self, csv_path: Optional[str | Path], time_column: Optional[str] = None):
        self.available = csv_path is not None and str(csv_path) != "" and Path(csv_path).exists()
        self.df: Optional[pd.DataFrame] = None
        if self.available:
            df = pd.read_csv(csv_path)
            df = _canonical_columns(df)
            df["_datetime"] = _build_datetime(df, time_column)
            df = df.dropna(subset=["_datetime"]).sort_values("_datetime").reset_index(drop=True)
            for k, v in OMNI_DEFAULTS.items():
                if k not in df.columns:
                    df[k] = v
            self.df = df
        else:
            self.df = None

    def values_at(self, times: Sequence[datetime]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        if self.df is None or len(self.df) == 0:
            for k in OMNI_SCALARS_RAW:
                if k == "year":
                    out[k] = np.array(np.mean([t.year for t in times]), dtype=np.float32)
                elif k == "day":
                    out[k] = np.array(np.mean([t.timetuple().tm_yday for t in times]), dtype=np.float32)
                elif k == "hour":
                    out[k] = np.array(np.mean([t.hour + t.minute / 60.0 for t in times]), dtype=np.float32)
                else:
                    out[k] = np.array(OMNI_DEFAULTS[k], dtype=np.float32)
            for k in OMNI_SEQ:
                out[k] = np.full((len(times),), OMNI_DEFAULTS[k], dtype=np.float32)
            return out

        assert self.df is not None
        dt_values = self.df["_datetime"].astype("int64").to_numpy() / 1e9
        req = np.array([t.astimezone(timezone.utc).timestamp() for t in times])
        idxs = np.searchsorted(dt_values, req)
        idxs = np.clip(idxs, 0, len(dt_values) - 1)
        # nearest neighbor adjustment
        prev = np.clip(idxs - 1, 0, len(dt_values) - 1)
        use_prev = np.abs(dt_values[prev] - req) < np.abs(dt_values[idxs] - req)
        idxs = np.where(use_prev, prev, idxs)
        rows = self.df.iloc[idxs]

        for k in OMNI_SCALARS_RAW:
            if k == "year":
                val = np.mean([t.year for t in times])
            elif k == "day":
                val = np.mean([t.timetuple().tm_yday for t in times])
            elif k == "hour":
                val = np.mean([t.hour + t.minute / 60.0 for t in times])
            else:
                val = pd.to_numeric(rows[k], errors="coerce").replace([np.inf, -np.inf], np.nan).mean()
                if not np.isfinite(val):
                    val = OMNI_DEFAULTS[k]
            out[k] = np.array(val, dtype=np.float32)
        for k in OMNI_SEQ:
            vals = pd.to_numeric(rows[k], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
            vals = np.nan_to_num(vals, nan=OMNI_DEFAULTS[k], posinf=OMNI_DEFAULTS[k], neginf=OMNI_DEFAULTS[k])
            out[k] = vals.astype(np.float32)
        return out


# -----------------------------------------------------------------------------
# Column correction utilities
# -----------------------------------------------------------------------------


def altitude_weights(alt_m: np.ndarray) -> np.ndarray:
    alt = np.asarray(alt_m, dtype=np.float32)
    if alt.ndim != 1:
        raise ValueError(f"IPE altitude must be 1-D, got {alt.shape}")
    if len(alt) == 1:
        return np.ones_like(alt)
    dh = np.zeros_like(alt, dtype=np.float32)
    dh[1:-1] = 0.5 * np.abs(alt[2:] - alt[:-2])
    dh[0] = abs(alt[1] - alt[0])
    dh[-1] = abs(alt[-1] - alt[-2])
    return np.maximum(dh, 1.0).astype(np.float32)


def compute_tec_from_ipe(ipe: np.ndarray, alt_m: np.ndarray) -> np.ndarray:
    """Compute TECU from IPE ion densities. ipe [10,T,Z,Y,X] -> [T,Y,X]."""
    ne = ipe[0:5].sum(axis=0)  # [T,Z,Y,X]
    dh = altitude_weights(alt_m)[None, :, None, None]
    return (ne * dh).sum(axis=1).astype(np.float32) / 1.0e16


def apply_gim_column_correction(
    ipe: np.ndarray,
    alt_m: np.ndarray,
    gim_vtec_tecu: np.ndarray,
    scale_min: float,
    scale_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-observable correction preserving the IPE vertical profile.

    Ion densities are scaled per (t,y,x) so that their integrated TEC matches GIM.
    This is the diagonal/profile-preserving special case of a minimum-perturbation
    GIM-consistent column correction.
    """
    out = ipe.copy().astype(np.float32)
    tec_prior = compute_tec_from_ipe(out, alt_m)  # [T,Y,X], TECU
    ratio = gim_vtec_tecu / np.maximum(tec_prior, 1.0e-6)
    ratio = np.nan_to_num(ratio, nan=1.0, posinf=scale_max, neginf=scale_min)
    ratio = np.clip(ratio, scale_min, scale_max).astype(np.float32)
    out[0:5] = out[0:5] * ratio[None, :, None, :, :]
    residual = gim_vtec_tecu - tec_prior
    return out, tec_prior.astype(np.float32), residual.astype(np.float32)


def add_density_noise_to_ipe_prior(
    ipe: np.ndarray,
    noise_std: float,
    density_floor: float = 1.0,
    noise_mode: str = "temporal_constant",
) -> np.ndarray:
    """Add safe multiplicative noise to the ion-density channels of an IPE prior.

    Noise is injected only into channels 0:5, because the explicit GIM
    decomposition uses these channels to form the electron-density prior and the
    column/null projections.  The default ``temporal_constant`` mode uses the
    same multiplicative perturbation for all frames in a window.  This preserves
    temporal smoothness and avoids artificial spikes in electron-continuity
    losses caused by independent per-frame noise being divided by dt.
    """
    out = ipe.copy().astype(np.float32)
    out[0:5] = np.maximum(out[0:5], density_floor).astype(np.float32)
    if noise_std <= 0.0:
        return out

    if noise_mode == "temporal_constant":
        # Shape [5,1,Z,Y,X], broadcast over T.
        noise_shape = (out[0:5].shape[0], 1, *out[0:5].shape[2:])
    elif noise_mode == "independent":
        # Independent noise at every (t,z,y,x).
        noise_shape = out[0:5].shape
    else:
        raise ValueError(f"Unknown gim_decomp_prior_noise_mode={noise_mode!r}")

    eps = np.random.normal(loc=0.0, scale=float(noise_std), size=noise_shape).astype(np.float32)
    eps = np.clip(eps, -4.0 * float(noise_std), 4.0 * float(noise_std))
    # Subtract 0.5*sigma^2 so the multiplicative factor has mean close to 1.
    factor = np.exp(eps - 0.5 * float(noise_std) ** 2).astype(np.float32)
    out[0:5] = np.maximum(out[0:5] * factor, density_floor).astype(np.float32)
    return out


def build_gim_decomposition_prior(
    ipe_raw: np.ndarray,
    ipe_corr: np.ndarray,
    source: str,
    noise_std: float,
    density_floor: float = 1.0,
    noise_mode: str = "temporal_constant",
) -> np.ndarray:
    """Build a framewise GIM-decomposition prior from the selected IPE state."""

    if source == "previous_corrected":
        prior = ipe_corr.copy().astype(np.float32)

    elif source == "current_raw":
        prior = ipe_raw.copy().astype(np.float32)

    else:
        raise ValueError(f"Unknown gim_decomp_prior_source={source!r}")

    if noise_std > 0:
        prior = prior + np.random.normal(0, noise_std, prior.shape).astype(np.float32)

    return prior


def _normalize_map(x: np.ndarray, scale: float = 100.0) -> np.ndarray:
    return np.nan_to_num(x / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# -----------------------------------------------------------------------------
# Main Dataset
# -----------------------------------------------------------------------------

def build_daywise_starts(
    pairs: List[WamIpePair],
    window_size: int,
    stride: int,
) -> List[int]:
    """
    Build sliding-window start indices inside each UTC day.

    Dataset can include many days, but one window will not cross midnight.
    """
    starts: List[int] = []

    n = len(pairs)
    i = 0

    while i < n:
        day = pairs[i].timestamp.date()
        j = i

        while j < n and pairs[j].timestamp.date() == day:
            j += 1

        # pairs[i:j] belongs to the same day
        if j - i >= window_size:
            starts.extend(range(i, j - window_size + 1, stride))

        i = j

    return starts

class GIMWAMIPEColumnDataset(Dataset):
    def __init__(self, cfg: GIMCoupledDatasetConfig):
        super().__init__()
        if cfg.window_size <= 0 or cfg.stride <= 0:
            raise ValueError("window_size and stride must be positive")

        self.cfg = cfg
        self.pairs = discover_pairs(cfg)

        # Build T=window_size windows inside each day only.
        # This avoids cross-day windows while still using all days in the dataset.
        self.starts = build_daywise_starts(
            self.pairs,
            window_size=cfg.window_size,
            stride=cfg.stride,
        )

        if not self.starts:
            raise RuntimeError(
                f"Not enough intra-day pairs ({len(self.pairs)}) for window_size={cfg.window_size}"
            )

        # Load first frame to establish target grid.
        self._frame_cache = OrderedDict()
        self._frame_cache_bytes = 0
        self.physics_cache_token = self._build_physics_cache_token()
        f0 = self._load_frame_raw(0)
        self.target_lat = f0["ipe_lat"]
        self.target_lon = f0["ipe_lon"]
        self.ionprf_profiles = None
        if cfg.ionprf_root is not None:
            self.ionprf_profiles = load_ionprf_profiles(
                cfg.ionprf_root, [pair.timestamp for pair in self.pairs],
                f0["ipe_alt"], self.target_lat, self.target_lon, cfg.cadence_hours,
            )
        self.gim_cache = GIMCache(cfg.gim_root_dir, self.target_lat, self.target_lon) if cfg.use_gim and cfg.gim_root_dir else None
        self.omni = OmniTable(cfg.omni_csv_path if cfg.use_omni else None, cfg.omni_time_column)
        self.history_lag = cfg.history_lag if cfg.history_lag is not None else cfg.window_size

        if cfg.verbose:
            print("=" * 80)
            print("GIMWAMIPEColumnDataset initialized")
            print(f"samples: {len(self.starts)}, frames: {len(self.pairs)}, window_size={cfg.window_size}")
            print(f"time range: {self.pairs[0].timestamp.isoformat()} -> {self.pairs[-1].timestamp.isoformat()}")
            print(f"target IPE grid: lat={self.target_lat.shape}, lon={self.target_lon.shape}")
            print(f"GIM enabled: {self.gim_cache is not None}; column correction: {cfg.apply_gim_column_correction}")
            print(f"OMNI csv available: {self.omni.available}")
            if self.ionprf_profiles is not None:
                count = sum(len(profiles) for profiles in self.ionprf_profiles.values())
                dates = {self.pairs[index].timestamp.date() for index in self.ionprf_profiles}
                print(f"COSMIC-2 ionPrf: {count} matched profiles across {len(self.ionprf_profiles)} frames and {len(dates)} dates")
            print("=" * 80)

    def __len__(self) -> int:
        return len(self.starts)

    def _build_physics_cache_token(self) -> int:
        digest = hashlib.blake2b(digest_size=8)
        digest.update(Path(__file__).read_bytes())
        identity_cfg = {key: value for key, value in asdict(self.cfg).items()
                        if not key.startswith("frame_cache_") and key != "ionprf_root"}
        digest.update(json.dumps(identity_cfg, sort_keys=True, default=str).encode("utf-8"))
        paths = set()
        for pair in self.pairs:
            digest.update(str(pair.timestamp).encode("utf-8"))
            paths.update(value for value in vars(pair).values() if isinstance(value, Path))
        if self.cfg.apply_gim_column_correction and self.cfg.gim_root_dir:
            paths.update(Path(self.cfg.gim_root_dir).rglob("*.npy"))
        for path in sorted(paths, key=str):
            stat = path.stat()
            digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
        return int.from_bytes(digest.digest(), "little") & ((1 << 63) - 1)

    @staticmethod
    def _frame_nbytes(frame: Mapping[str, Any]) -> int:
        seen, size = set(), 0
        for value in frame.values():
            if isinstance(value, np.ndarray):
                # Count retained backing arrays once, including cropped views.
                while isinstance(value.base, np.ndarray):
                    value = value.base
                if id(value) not in seen:
                    size += value.nbytes
                    seen.add(id(value))
        return size

    def _load_frame_raw(self, idx: int) -> Dict[str, Any]:
        limit = self.cfg.frame_cache_max_frames
        byte_limit = max(0, int(self.cfg.frame_cache_max_gb * (1024 ** 3)))
        if limit <= 0 or byte_limit == 0:
            self._frame_cache.clear()
            self._frame_cache_bytes = 0
            return self._load_frame_uncached(idx)
        while self._frame_cache and (len(self._frame_cache) > limit
                                     or self._frame_cache_bytes > byte_limit):
            _, old = self._frame_cache.popitem(last=False)
            self._frame_cache_bytes -= self._frame_nbytes(old)
        if idx in self._frame_cache:
            self._frame_cache.move_to_end(idx)
            return self._frame_cache[idx]
        frame = self._load_frame_uncached(idx)
        size = self._frame_nbytes(frame)
        if size > byte_limit:
            return frame
        while self._frame_cache and (len(self._frame_cache) >= limit
                                     or self._frame_cache_bytes + size > byte_limit):
            _, old = self._frame_cache.popitem(last=False)
            self._frame_cache_bytes -= self._frame_nbytes(old)
        self._frame_cache[idx] = frame
        self._frame_cache_bytes += size
        return frame

    def _load_frame_uncached(self, idx: int) -> Dict[str, Any]:
        p = self.pairs[idx]
        ipe = _load_float32(p.ipe_data)         # [10,Z,Y,X]
        wam = _load_float32(p.wam_data)          # [7,Z,Y,X]
        ipe_lat = _load_float32(p.ipe_lat)
        ipe_lon = _load_float32(p.ipe_lon)
        ipe_alt = 1000 * _load_float32(p.ipe_alt)
        wam_lat = _load_float32(p.wam_lat)
        wam_lon = _load_float32(p.wam_lon)
        wam_height = _load_float32(p.wam_height) # [Z,Y,X]
        if self.cfg.fix_nonfinite:
            ipe = _fix_nonfinite(ipe, str(p.ipe_data), self.cfg.fill_abs_threshold)
            wam = _fix_nonfinite(wam, str(p.wam_data), self.cfg.fill_abs_threshold)
            ipe_alt = _fix_nonfinite(ipe_alt, str(p.ipe_alt), self.cfg.fill_abs_threshold)
            wam_height = _fix_nonfinite(wam_height, str(p.wam_height), self.cfg.fill_abs_threshold)

        if ipe.ndim != 4 or ipe.shape[0] != 10:
            raise ValueError(f"IPE must be [10,Z,Y,X], got {ipe.shape} at {p.ipe_data}")
        if wam.ndim != 4 or wam.shape[0] != 7:
            raise ValueError(f"WAM must be [7,Z,Y,X], got {wam.shape} at {p.wam_data}")
        if wam_height.ndim != 3:
            raise ValueError(f"WAM height must be [Z,Y,X], got {wam_height.shape}")

        # Ensure IPE altitude and lat/lon are increasing.
        ipe_alt, [ipe] = _ensure_increasing(ipe_alt, [ipe], axis=1, name="ipe_alt_m")
        ipe_lat, [ipe] = _ensure_increasing(ipe_lat, [ipe], axis=2, name="ipe_lat")
        ipe_lon, [ipe] = _ensure_increasing(ipe_lon, [ipe], axis=3, name="ipe_lon")
        wam_lat, [wam, wam_height] = _ensure_increasing(wam_lat, [wam, wam_height], axis=2, name="wam_lat")
        wam_lon, [wam, wam_height] = _ensure_increasing(wam_lon, [wam, wam_height], axis=3, name="wam_lon")

        if self.cfg.drop_duplicate_lon:
            ipe_lon, [ipe] = _drop_duplicate_lon(ipe_lon, [ipe])
            wam_lon, [wam, wam_height] = _drop_duplicate_lon(wam_lon, [wam, wam_height])

        # ------------------------------------------------------------------
        # Local horizontal crop.
        # Use IPE lat/lon as the target local grid.
        # WAM will either be cropped directly if already on the same grid,
        # or interpolated onto this cropped IPE grid below.
        # ------------------------------------------------------------------
        if _has_local_crop(self.cfg):
            assert self.cfg.local_lat_min is not None
            assert self.cfg.local_lat_max is not None
            assert self.cfg.local_lon_min is not None
            assert self.cfg.local_lon_max is not None

            wam_same_as_ipe_before_crop = same_latlon(wam_lat, wam_lon, ipe_lat, ipe_lon)

            lat_idx = _local_lat_indices(
                ipe_lat,
                self.cfg.local_lat_min,
                self.cfg.local_lat_max,
            )
            lon_idx, lon_local = _local_lon_indices_and_values(
                ipe_lon,
                self.cfg.local_lon_min,
                self.cfg.local_lon_max,
            )

            # Crop IPE target grid.
            ipe = _crop_last2_by_indices(ipe, lat_idx, lon_idx)
            ipe_lat = ipe_lat[lat_idx].astype(np.float32)
            ipe_lon = lon_local.astype(np.float32)

            # If WAM was already on the same horizontal grid as IPE,
            # crop it by the same indices. Otherwise keep full WAM for
            # interpolation onto the cropped IPE grid below.
            if wam_same_as_ipe_before_crop:
                wam = _crop_last2_by_indices(wam, lat_idx, lon_idx)
                wam_height = _crop_last2_by_indices(wam_height, lat_idx, lon_idx)
                wam_lat = ipe_lat.copy()
                wam_lon = ipe_lon.copy()

        # Interpolate WAM horizontally to IPE grid if needed.
        if not same_latlon(wam_lat, wam_lon, ipe_lat, ipe_lon):
            wam = interpolate_last2(wam, wam_lat, wam_lon, ipe_lat, ipe_lon)
            wam_height = interpolate_last2(wam_height, wam_lat, wam_lon, ipe_lat, ipe_lon)
            if self.cfg.fix_nonfinite:
                wam = _fix_nonfinite(wam, f"{p.wam_data} after interpolation", self.cfg.fill_abs_threshold)
                wam_height = _fix_nonfinite(wam_height, f"{p.wam_height} after interpolation",
                                            self.cfg.fill_abs_threshold)
            wam_lat = ipe_lat
            wam_lon = ipe_lon

        return {
            "stem": p.stem,
            "timestamp": p.timestamp,
            "ipe": ipe,
            "wam": wam,
            "ipe_lat": ipe_lat,
            "ipe_lon": ipe_lon,
            "ipe_alt": ipe_alt,
            "wam_height": wam_height,
        }

    def _load_window(self, start: int) -> Dict[str, Any]:
        frames = [self._load_frame_raw(i) for i in range(start, start + self.cfg.window_size)]
        times = [f["timestamp"] for f in frames]

        ipe_raw = np.stack([f["ipe"] for f in frames], axis=1).astype(np.float32, copy=False)  # [10,T,Z,Y,X]
        wam = np.stack([f["wam"] for f in frames], axis=1).astype(np.float32, copy=False)      # [7,T,Z,Y,X]
        wam_h = np.stack([f["wam_height"] for f in frames], axis=0).astype(np.float32, copy=False)  # [T,Z,Y,X]
        ipe_alt = frames[0]["ipe_alt"].astype(np.float32)
        lat = frames[0]["ipe_lat"].astype(np.float32)
        lon = frames[0]["ipe_lon"].astype(np.float32)
        t0 = times[0]
        time_hours = np.array([(t - t0).total_seconds() / 3600.0 for t in times], dtype=np.float32)
        utc_times = [t.astimezone(timezone.utc) for t in times]
        utc_hour = np.array(
            [t.hour + t.minute / 60.0 + t.second / 3600.0 + t.microsecond / 3.6e9 for t in utc_times],
            dtype=np.float32,
        )

        # GIM VTEC and column correction.
        # Always compute the IPE-prior TEC first; it is used as a robust fallback
        # if GIM loading, spatial interpolation, or temporal interpolation fails.
        tec_prior_ref = compute_tec_from_ipe(ipe_raw, ipe_alt).astype(np.float32)  # [T,Y,X]
        tec_prior_ref = _fix_nonfinite(tec_prior_ref, "tec_prior_ref", threshold=1.0e6)

        if self.gim_cache is not None:
            gim_vtec = self.gim_cache.vtec_at_times(times)  # [T,Y,X]
        else:
            gim_vtec = tec_prior_ref.copy()  # fallback pseudo-GIM

        gim_vtec = _fill_nonfinite_with_ref(gim_vtec, tec_prior_ref, "TEC_GIM")

        if self.cfg.apply_gim_column_correction and self.gim_cache is not None:
            ipe_corr, _, _ = apply_gim_column_correction(
                ipe=ipe_raw,
                alt_m=ipe_alt,
                gim_vtec_tecu=gim_vtec,
                scale_min=self.cfg.column_scale_min,
                scale_max=self.cfg.column_scale_max,
            )
        else:
            ipe_corr = ipe_raw.copy()

        ipe_corr = _fix_nonfinite(ipe_corr, "ipe_corr", self.cfg.fill_abs_threshold)

        # ------------------------------------------------------------------
        # Build the explicit GIM-decomposition prior.
        # This is the baseline N_e^0 used by:
        #   DeltaTEC = TEC_GIM - H(N_e^0),
        #   DeltaNe_col = C(DeltaTEC; N_e^0),
        #   DeltaNe_null = P_null(Ne_pred - N_e^0).
        # ------------------------------------------------------------------
        ipe_decomp_prior = build_gim_decomposition_prior(
            ipe_raw=ipe_raw,
            ipe_corr=ipe_corr,
            source=self.cfg.gim_decomp_prior_source,
            noise_std=self.cfg.gim_decomp_prior_noise_std,
            density_floor=self.cfg.gim_decomp_prior_density_floor,
            noise_mode=self.cfg.gim_decomp_prior_noise_mode,
        )
        ipe_decomp_prior = _fix_nonfinite(ipe_decomp_prior, "ipe_decomp_prior", self.cfg.fill_abs_threshold)

        # The TEC prior and TEC residual must be recomputed from the same
        # decomposition prior. Otherwise the analytic GIM column correction would
        # be inconsistent with its baseline profile.
        tec_prior = compute_tec_from_ipe(ipe_decomp_prior, ipe_alt).astype(np.float32)
        tec_prior = _fill_nonfinite_with_ref(tec_prior, tec_prior_ref, "TEC_IPE_PRIOR")
        tec_residual = gim_vtec - tec_prior
        tec_residual = _fill_nonfinite_with_ref(tec_residual, np.zeros_like(tec_prior_ref), "TEC_RESIDUAL")

        omni_times = [t - timedelta(days=self.cfg.omni_lag_days) for t in times]
        omni = self.omni.values_at(omni_times)
        # ``year``, ``day`` and ``hour`` must describe the target window, not
        # the lagged OMNI sampling time.
        omni["year"] = np.array(np.mean([t.year for t in times]), dtype=np.float32)
        omni["day"] = np.array(np.mean([t.timetuple().tm_yday for t in times]), dtype=np.float32)
        omni["hour"] = np.array(np.mean([t.hour + t.minute / 60.0 for t in times]), dtype=np.float32)

        sample: Dict[str, Any] = {
            "wam_x0": wam,
            "ipe_x0": ipe_corr,
            # GIM-decomposition prior.
            "ipe_x0_raw": ipe_decomp_prior,
            "lat_deg": lat,
            "lon_deg": lon,
            "ipe_alt_m": ipe_alt,
            "wam_height_m": wam_h,
            "time_hours": time_hours,
            "utc_hour": utc_hour,
            "TEC_GIM": gim_vtec.astype(np.float32),
            "TEC_IPE_PRIOR": tec_prior.astype(np.float32),
            "TEC_RESIDUAL": tec_residual.astype(np.float32),
            "physics_frame_ids": np.arange(start, start + self.cfg.window_size, dtype=np.int64),
            # Window-level GIM/nonfinite correction can depend on window medians.
            "physics_cache_token": np.array(
                self.physics_cache_token ^ (start if self.cfg.apply_gim_column_correction and self.cfg.fix_nonfinite else 0),
                dtype=np.int64,
            ),
        }
        sample.update(omni)
        if self.ionprf_profiles is not None:
            matched = [
                (index - start, self.ionprf_profiles[index])
                for index in range(start, start + self.cfg.window_size)
                if index in self.ionprf_profiles
            ]
            sample["ionprf_frame_index"] = np.repeat(
                np.array([frame for frame, _ in matched], dtype=np.int64),
                np.array([len(profiles) for _, profiles in matched], dtype=np.int64),
            )
            sample["ionprf_profiles"] = (
                np.concatenate([profiles for _, profiles in matched]) if matched
                else np.empty((0, len(ipe_alt), 3), dtype=np.float32)
            )
        if self.cfg.fix_nonfinite:
            _assert_all_finite_sample(sample)
        return sample

    def __getitem__(self, index: int) -> Dict[str, Any]:
        start = self.starts[index]
        sample = self._load_window(start)
        if self.cfg.include_history:
            hist_start = start - self.history_lag
            if hist_start >= 0:
                hist = self._load_window(hist_start)
                sample["cond_history_wam"] = hist["wam_x0"]
                sample["cond_history_ipe"] = hist["ipe_x0"]
            else:
                sample["cond_history_wam"] = np.zeros_like(sample["wam_x0"], dtype=np.float32)
                sample["cond_history_ipe"] = np.zeros_like(sample["ipe_x0"], dtype=np.float32)

        if not self.cfg.return_torch:
            return sample

        out: Dict[str, Any] = {}
        for k, v in sample.items():
            if k in ("physics_frame_ids", "physics_cache_token", "ionprf_frame_index"):
                out[k] = torch.as_tensor(v, dtype=torch.int64)
            elif isinstance(v, np.ndarray):
                if v.dtype.kind in {"f", "i", "u", "b"}:
                    out[k] = torch.from_numpy(v.astype(np.float32, copy=False))
                else:
                    out[k] = v
            else:
                out[k] = torch.as_tensor(v, dtype=torch.float32) if isinstance(v, (float, int, np.floating, np.integer)) else v
        return out


def collate_gim_wam_ipe(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in batch[0].keys():
        vals = [b[k] for b in batch]
        if torch.is_tensor(vals[0]) and k in ("ionprf_frame_index", "ionprf_profiles"):
            out[k] = torch.nn.utils.rnn.pad_sequence(
                vals, batch_first=True, padding_value=-1 if k == "ionprf_frame_index" else 0,
            )
        elif torch.is_tensor(vals[0]):
            out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = vals
    return out


if __name__ == "__main__":
    cfg = GIMCoupledDatasetConfig(
        ipe_data_dir=r"F:\wamipe_npy\ipe\data\20260316",
        ipe_coord_dir=r"F:\wamipe_npy\ipe\coor\20260316",
        wam_data_dir=r"F:\wamipe_npy\wam\data\20260316",
        wam_coord_dir=r"F:\wamipe_npy\wam\coor\20260316",
        gim_root_dir=r"F:\igs_gim_npy",
        omni_csv_path=r"",
        window_size=1,
        pair_mode="stem",
        fallback_start_datetime="2026-03-16T00:00:00Z",
    )
    ds = GIMWAMIPEColumnDataset(cfg)
    s = ds[0]
    for k, v in s.items():
        if torch.is_tensor(v):
            print(k, tuple(v.shape), v.dtype)
        else:
            print(k, type(v), v)


# ---------------------------------------------------------------------------
# Rolling (H,S) dataset
# ---------------------------------------------------------------------------
OMNI_PHYSICAL_DRIVERS = ("f107", "sunspot_rz", "kp_x10", "ap", "dst", "ae") + tuple(OMNI_SEQ)


def build_contiguous_starts(
    pairs: List[WamIpePair],
    window_size: int,
    stride: int,
    cadence_hours: float,
) -> List[int]:
    """Sliding-window starts over the whole timeline, breaking only on real gaps."""
    tol = timedelta(hours=cadence_hours) * 1.5
    starts: List[int] = []
    n = len(pairs)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and (pairs[j + 1].timestamp - pairs[j].timestamp) <= tol:
            j += 1
        run_len = j - i + 1
        if run_len >= window_size:
            starts.extend(range(i, i + run_len - window_size + 1, stride))
        i = j + 1
    return starts


def _circular_hour(times: List[datetime]) -> float:
    h = np.array([t.hour + t.minute / 60.0 + t.second / 3600.0 for t in times], dtype=np.float32)
    ang = 2.0 * np.pi * h / 24.0
    return float(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * 24.0 / (2.0 * np.pi)) % 24.0


class RollingDataset(GIMWAMIPEColumnDataset):
    """Cross-midnight windows with per-frame OMNI values and UTC hours."""

    def __init__(
        self,
        cfg: GIMCoupledDatasetConfig,
        history_len: int,
        suffix_len: int,
        omni_update_mode: str = "daily",
    ) -> None:
        self.history_len = int(history_len)
        self.suffix_len = int(suffix_len)
        if omni_update_mode not in ("daily", "fixed"):
            raise ValueError('omni_update_mode must be "daily" or "fixed"')
        self.omni_update_mode = omni_update_mode
        cfg.window_size = self.history_len + self.suffix_len
        super().__init__(cfg)
        self.starts = build_contiguous_starts(
            self.pairs, cfg.window_size, cfg.stride, cfg.cadence_hours,
        )
        if not self.starts:
            raise RuntimeError(f"No contiguous windows of size {cfg.window_size}")
        self._fixed_omni = {}
        if cfg.use_omni and omni_update_mode == "fixed":
            first_time = self.pairs[self.starts[0]].timestamp - timedelta(days=cfg.omni_lag_days)
            first_values = self.omni.values_at([first_time])
            self._fixed_omni = {
                key: float(np.asarray(first_values[key]).reshape(-1)[0])
                for key in OMNI_PHYSICAL_DRIVERS
            }

    def _load_window(self, start: int) -> Dict[str, Any]:
        sample = super()._load_window(start)
        times = [self.pairs[k].timestamp for k in range(start, start + self.cfg.window_size)]
        T = self.cfg.window_size

        sample["hour"] = np.array(_circular_hour(times), dtype=np.float32)

        # Fixed mode uses the first trajectory driver's values throughout the window.
        for key, value in self._fixed_omni.items():
            sample[key] = np.full(T, value, dtype=np.float32)
        return sample
