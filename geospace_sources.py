"""Public WAM-IPE downloads, NetCDF geometry, and local OMNI drivers.

Product documentation: https://www.spaceweather.gov/products/wam-ipe
OMNI record/fill definitions: https://omniweb.gsfc.nasa.gov/html/ow_data.html
State variables in NetCDF are inspected for dimensions only.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd


NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/wfs/prod/"
STATE_FIELDS = {
    "wam": ("temp_neutral", "O_Density", "O2_Density", "N2_Density", "u_neutral", "v_neutral", "w_neutral"),
    "ipe": ("O_plus_density", "H_plus_density", "He_plus_density", "N_plus_density", "N2_plus_density",
            "ion_temperature", "electron_temperature", "eastward_exb_velocity", "northward_exb_velocity",
            "upward_exb_velocity"),
}
OMNI_COLUMNS = {"by_gsm": 15, "bz_gsm": 16, "proton_density": 23, "flow_speed": 24,
                "flow_pressure": 28, "electric_field": 35, "kp_x10": 38, "sunspot_rz": 39,
                "dst": 40, "ae": 41, "ap": 49, "f107": 50}
OMNI_FILL = {"by_gsm": 999.9, "bz_gsm": 999.9, "proton_density": 999.9, "flow_speed": 9999,
             "flow_pressure": 99.99, "electric_field": 999.99, "kp_x10": 99,
             "sunspot_rz": 999, "dst": 99999, "ae": 9999, "ap": 999, "f107": 999.9}


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            self.links.extend(value for key, value in attrs if key.lower() == "href" and value)


def _open_url(url):
    if urlparse(url).scheme != "https":
        raise ValueError("WAM-IPE downloads require an HTTPS URL")
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "WAM-IPE-geospace/1.0"}), timeout=30)


def _listing(url):
    with _open_url(url) as response:
        parser = _Links()
        parser.feed(response.read(4 * 1024 * 1024).decode("utf-8", errors="replace"))
    return parser.links


def discover_wamipe_urls():
    """Choose the first complete 3-D pair in the latest published WFS cycle."""
    days = sorted((name for name in _listing(NOMADS) if re.fullmatch(r"wfs\.\d{8}/", name)), reverse=True)
    for day in days:
        day_url = urljoin(NOMADS, day)
        cycles = sorted((name for name in _listing(day_url) if re.fullmatch(r"(?:00|06|12|18)/", name)), reverse=True)
        for cycle in cycles:
            cycle_url = urljoin(day_url, cycle)
            candidates = {"wam": {}, "ipe": {}}
            for name in _listing(cycle_url):
                match = re.fullmatch(r"wfs\.t\d{2}z\.(wam10|gsm10|ipe10)\.(\d{8}_\d{6})\.nc", name)
                if match:
                    branch = "ipe" if match[1] == "ipe10" else "wam"
                    candidates[branch][match[2]] = urljoin(cycle_url, name)
            common = sorted(set(candidates["wam"]) & set(candidates["ipe"]))
            if common:
                return {key: values[common[0]] for key, values in candidates.items()}
    raise FileNotFoundError("No complete wam10/ipe10 pair in the NOAA WFS listing; use explicit --wam_url and --ipe_url")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url, directory):
    """Cache an atomic download by URL, validating bytes before reuse."""
    name = Path(urlparse(url).path).name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.nc4?", name):
        raise ValueError("Use a direct .nc/.nc4 download URL")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(url.encode()).hexdigest()[:12] + "_" + name)
    sidecar = path.with_suffix(path.suffix + ".json")
    if path.is_file() and sidecar.is_file():
        try:
            record = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        if record.get("url") == url and record.get("sha256") == _sha256(path):
            print(f"Using cached WAM-IPE file: {path}", flush=True)
            return path, record
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url}", flush=True)
    with _open_url(url) as response, temporary.open("wb") as stream:
        expected = response.headers.get("Content-Length")
        received, digest = 0, hashlib.sha256()
        for block in iter(lambda: response.read(1024 * 1024), b""):
            stream.write(block)
            digest.update(block)
            received += len(block)
        if expected is not None and received != int(expected):
            raise IOError(f"Incomplete download: received {received} of {expected} bytes")
        record = {"url": url, "resolved_url": response.url, "bytes": received,
                  "sha256": digest.hexdigest(), "downloaded_utc": datetime.now(timezone.utc).isoformat()}
    with temporary.open("rb") as stream:
        signature = stream.read(8)
    if not (signature.startswith(b"CDF") or signature == b"\x89HDF\r\n\x1a\n"):
        raise ValueError(f"Response is not a NetCDF file: {url}")
    temporary.replace(path)
    sidecar.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path, record


def prepare_remote_templates(args):
    if not (args.download_wamipe or args.wam_url or args.ipe_url):
        return
    if args.wam_template is not None or args.ipe_template is not None:
        raise ValueError("Choose local template paths or remote downloads in a single run")
    if bool(args.wam_url) != bool(args.ipe_url):
        raise ValueError("Provide both --wam_url and --ipe_url")
    urls = {"wam": args.wam_url, "ipe": args.ipe_url} if args.wam_url else discover_wamipe_urls()
    records = {}
    for branch, url in urls.items():
        path, records[branch] = download_file(url, args.download_dir)
        setattr(args, branch + "_template", path)
    args.download_sources = records


def _zyx_layout(variable):
    dimensions = variable.dimensions
    choices = (("x03", "alt", "altitude", "lev", "level", "z"),
               ("x02", "lat", "latitude", "y"), ("x01", "lon", "longitude", "x"))
    axes = []
    for aliases in choices:
        found = [name for name in dimensions if name.lower() in aliases]
        if len(found) != 1:
            raise ValueError(f"Cannot identify Z/Y/X dimensions in {variable.name}: {dimensions}")
        axes.append(found[0])
    other = [name for name in dimensions if name not in axes]
    if any(name.lower() not in ("time", "times", "forecast_time") for name in other):
        raise ValueError(f"Unexpected dimensions in {variable.name}: {other}")
    return axes


def _coordinate_array(variable, volume=False):
    if volume:
        axes = _zyx_layout(variable)
        selection = tuple(slice(None) if name in axes else 0 for name in variable.dimensions)
        remaining = [name for name in variable.dimensions if name in axes]
        value = variable[selection].transpose([remaining.index(name) for name in axes])
    else:
        value = variable[:]
    return np.ma.asarray(value, dtype=np.float32).filled(np.nan)


def _height_unit(unit):
    word = str(unit).strip().lower()
    if word in ("m", "meter", "meters", "metre", "metres"):
        return "m"
    if word in ("km", "kilometer", "kilometers", "kilometre", "kilometres"):
        return "km"
    return None


def read_netcdf_template(path, branch):
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise ImportError("NetCDF template input requires netCDF4; install it in the plotting Python environment") from exc
    with Dataset(path, "r") as source:
        shapes = []
        for name in STATE_FIELDS[branch]:
            if name not in source.variables:
                raise ValueError(f"{path} lacks {name}; select a full 3-D {branch}10 product")
            variable = source.variables[name]
            axes = _zyx_layout(variable)
            shapes.append(tuple(variable.shape[variable.dimensions.index(axis)] for axis in axes))
        if len(set(shapes)) != 1:
            raise ValueError(f"Inconsistent state-variable grid dimensions in {path}")
        coordinates, descriptions = {}, {}
        names = {"lat": ("lat", "latitude", "x02"), "lon": ("lon", "longitude", "x01")}
        names["alt" if branch == "ipe" else "height"] = (("alt", "altitude", "x03") if branch == "ipe" else ("height",))
        for component, choices in names.items():
            name = next((name for name in choices if name in source.variables), None)
            if name is None:
                raise ValueError(f"No {component} coordinate variable in {path}")
            variable = source.variables[name]
            key = branch + "_" + component
            coordinates[key] = _coordinate_array(variable, volume=component == "height")
            descriptions[key] = {"path": str(Path(path).resolve()) + "::" + name,
                                 "units": getattr(variable, "units", "")}
        height_key = "ipe_alt" if branch == "ipe" else "wam_height"
        unit = _height_unit(descriptions[height_key]["units"])
    return (len(STATE_FIELDS[branch]), *shapes[0]), coordinates, descriptions, unit


def read_omni_drivers(path, target_unix, lag_days):
    """Nearest-record lookup, matching the native dataset, with explicit validity checks."""
    path = Path(path)
    if path.suffix.lower() == ".dat":
        raw = pd.read_csv(path, sep=r"\s+", header=None, comment="#")
        if raw.shape[1] not in (55, 56):
            raise ValueError("OMNI DAT input must use the 55/56-column OMNI2 daily/hourly format")
        frame = pd.DataFrame({name: raw[index] for name, index in OMNI_COLUMNS.items()})
        dates = (pd.to_datetime(raw[0].astype(str), format="%Y", utc=True)
                 + pd.to_timedelta(raw[1] - 1, unit="D") + pd.to_timedelta(raw[2], unit="h"))
    else:
        frame = pd.read_csv(path)
        frame = frame.rename(columns={name: name.strip().lower().replace(" ", "_") for name in frame.columns})
        time_name = next((key for key in ("datetime", "date_time", "timestamp", "time", "date") if key in frame), None)
        if time_name is not None:
            dates = pd.to_datetime(frame[time_name], utc=True, errors="coerce")
        elif "year" in frame and ("day" in frame or "doy" in frame):
            dates = (pd.to_datetime(frame["year"].astype(str), format="%Y", utc=True)
                     + pd.to_timedelta(frame["doy" if "doy" in frame else "day"] - 1, unit="D")
                     + pd.to_timedelta(frame.get("hour", 0), unit="h"))
        else:
            raise ValueError("OMNI CSV needs a date/datetime column or year and day-of-year columns")
        aliases = {"f10.7": "f107", "f10_7": "f107", "rz": "sunspot_rz", "sunspot": "sunspot_rz",
                   "speed": "flow_speed", "np": "proton_density", "pressure": "flow_pressure"}
        frame = frame.rename(columns={key: value for key, value in aliases.items() if value not in frame})
        if "kp" in frame and "kp_x10" not in frame:
            frame["kp_x10"] = pd.to_numeric(frame["kp"], errors="coerce") * 10
    if dates.isna().any() or not len(dates):
        raise ValueError(f"Invalid or empty OMNI time column: {path}")
    seconds = dates.to_numpy(dtype="datetime64[ns]").astype(np.int64) / 1e9
    order = np.argsort(seconds)
    seconds, frame = seconds[order], frame.iloc[order].reset_index(drop=True)
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("OMNI input has duplicate timestamps")
    cadence = float(np.median(np.diff(seconds))) if len(seconds) > 1 else 86400.0
    requested = np.asarray(target_unix, dtype=np.float64) - float(lag_days) * 86400
    if np.any(requested < seconds[0]) or np.any(requested >= seconds[-1] + cadence):
        raise ValueError(f"Requested lagged dates are outside OMNI coverage in {path}; adjust start_time or omni_lag_days")
    following = np.clip(np.searchsorted(seconds, requested), 0, len(seconds) - 1)
    previous = np.clip(following - 1, 0, len(seconds) - 1)
    indices = np.where(np.abs(seconds[previous] - requested) < np.abs(seconds[following] - requested), previous, following)
    distance = np.abs(seconds[indices] - requested)
    last_interval = (indices == len(seconds) - 1) & (requested >= seconds[-1])
    if np.any((distance > cadence / 2 + 1e-3) & ~last_interval):
        raise ValueError("Requested OMNI interval crosses a missing time record")
    values = {}
    for name, fill in OMNI_FILL.items():
        data = (pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64, copy=True)
                if name in frame else np.full(len(frame), np.nan))
        data[~np.isfinite(data) | np.isclose(data, fill, rtol=0, atol=1e-3)] = np.nan
        values[name] = data[indices].astype(np.float32)
    provenance = {"kind": "OMNI file", "path": str(path.resolve()), "sha256": _sha256(path),
                  "lag_days": float(lag_days), "sampling": "nearest record; ties select later record",
                  "source_cadence_seconds": cadence, "source_time_unix": seconds[indices].tolist(),
                  "requested_time_unix": requested.tolist(),
                  "missing_counts": {key: int((~np.isfinite(value)).sum()) for key, value in values.items()}}
    return values, provenance
