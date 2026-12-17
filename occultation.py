"""Collocate COSMIC-2 ionPrf electron-density profiles to the IPE grid."""

from collections import defaultdict
from datetime import datetime, timezone
from io import BytesIO
import os
from pathlib import Path
import re
from tarfile import open as open_tar
from typing import Sequence

import numpy as np
from scipy.io import netcdf_file


GPS_EPOCH_UNIX = datetime(1980, 1, 6, tzinfo=timezone.utc).timestamp()
GPS_UTC_OFFSET_SECONDS = 18  # COSMIC-2 mission dates
F2_BASE_KM = 200.0
ARCHIVE_DATE = re.compile(r"ionPrf_.*?(\d{4}_\d{3})\.tar\.gz$")


def training_ionprf_root() -> str:
    path = os.environ.get("TEC_IONPRF_ROOT", "").strip()
    if not path:
        raise ValueError("Set TEC_IONPRF_ROOT to the COSMIC-2 ionPrf archive directory or a daily archive.")
    return path


def _profile_on_grid(
    profile: netcdf_file,
    alt_km: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> np.ndarray | None:
    """Return [Z,3] rows of fractional horizontal indices and Ne in m^-3."""
    height = profile.variables["MSL_alt"]
    density = profile.variables["ELEC_dens"]
    if height.units != b"km" or density.units != b"el/cm3":
        raise ValueError("ionPrf must use km for MSL_alt and el/cm3 for ELEC_dens")
    z, y, x, ne = (
        np.asarray(profile.variables[key].data, dtype=np.float64)
        for key in ("MSL_alt", "GEO_lat", "GEO_lon", "ELEC_dens")
    )
    if z.ndim != 1 or len(z) < 3 or any(a.shape != z.shape for a in (y, x, ne)):
        return None
    if not np.isfinite(z).all() or not np.all(np.diff(z) > 0.0):
        return None

    density_valid = np.isfinite(ne) & (ne > 0.0) & (ne <= 1e8)
    f2 = (z >= F2_BASE_KM) & density_valid
    if not f2.any():
        return None
    peak = int(np.argmax(np.where(f2, ne, -np.inf)))

    # Keep the contiguous valid tangent track around the observed peak.
    valid_lon = np.isfinite(x) & (np.abs(x) <= 360.0)
    x[valid_lon] = (x[valid_lon] - lon_deg[0]) % 360.0 + lon_deg[0]
    valid = (
        density_valid & valid_lon & (lon_deg[0] <= x) & (x <= lon_deg[-1])
        & (lat_deg[0] <= y) & (y <= lat_deg[-1])
    )
    if not valid[peak]:
        return None
    below = np.flatnonzero(~valid[:peak])
    above = np.flatnonzero(~valid[peak + 1:])
    first = int(below[-1]) + 1 if below.size else 0
    stop = peak + 1 + int(above[0]) if above.size else len(z)
    if peak == first or peak == stop - 1 or ne[peak - 1] >= ne[peak] or ne[peak + 1] >= ne[peak]:
        return None

    take = (alt_km >= max(F2_BASE_KM, z[first])) & (alt_km <= z[stop - 1])
    height = alt_km[take]
    if height.size < 3 or not height[0] < z[peak] < height[-1]:
        return None
    track = slice(first, stop)
    observed = np.interp(height, z[track], ne[track]) * 1e6
    if not 0 < observed.argmax() < len(observed) - 1:
        return None
    values = np.zeros((len(alt_km), 3), dtype=np.float32)
    values[take, 0] = np.interp(np.interp(height, z[track], y[track]), lat_deg, np.arange(len(lat_deg)))
    values[take, 1] = np.interp(np.interp(height, z[track], x[track]), lon_deg, np.arange(len(lon_deg)))
    values[take, 2] = observed
    return values


def load_ionprf_profiles(
    source: str,
    times: Sequence[datetime],
    alt_m: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    cadence_hours: float,
) -> dict[int, np.ndarray]:
    """Index valid profiles by nearest frame, using only the training interval."""
    root = Path(source).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"COSMIC-2 ionPrf archive path does not exist: {root}")
    frame_times = np.asarray([t.timestamp() for t in times], dtype=np.float64)
    dates = {t.date() for t in times}
    max_offset = min(300.0, cadence_hours * 1800.0)
    alt_km = alt_m.astype(np.float64) / 1000.0
    archives = {}
    for path in sorted(root.rglob("*ionPrf_*.tar.gz") if root.is_dir() else [root]):
        match = ARCHIVE_DATE.search(path.name)
        if match is None:
            continue
        day = datetime.strptime(match[1], "%Y_%j").date()
        if day in dates:
            if day in archives:
                raise ValueError(f"Multiple ionPrf archives for {day}: {archives[day]} and {path}")
            archives[day] = path
    if not archives:
        raise FileNotFoundError(f"No ionPrf daily tar.gz archives in {root} for {min(dates)} through {max(dates)}")

    profiles = defaultdict(list)
    for archive in archives.values():
        with open_tar(archive, "r|gz") as source_tar:
            for member in source_tar:
                name = Path(member.name).name
                if not member.isfile() or not name.startswith("ionPrf_") or not name.endswith(("_nc", ".nc")):
                    continue
                with source_tar.extractfile(member) as stream:
                    data = stream.read()
                with netcdf_file(BytesIO(data), "r", mmap=False) as profile:
                    stamp = GPS_EPOCH_UNIX + float(getattr(profile, "edmaxtime", np.nan)) - GPS_UTC_OFFSET_SECONDS
                    if not frame_times[0] <= stamp <= frame_times[-1]:
                        continue
                    right = min(int(np.searchsorted(frame_times, stamp)), len(frame_times) - 1)
                    left = max(0, right - 1)
                    index = left if stamp - frame_times[left] <= frame_times[right] - stamp else right
                    if abs(frame_times[index] - stamp) > max_offset:
                        continue
                    values = _profile_on_grid(profile, alt_km, lat_deg, lon_deg)
                    if values is not None:
                        profiles[index].append(values)
    if not profiles:
        raise RuntimeError(f"No valid COSMIC-2 ionPrf profiles match the training times and IPE grid in {root}")
    return {index: np.stack(values) for index, values in profiles.items()}
