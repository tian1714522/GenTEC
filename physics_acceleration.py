"""Compact geometry and bounded CPU/GPU/disk caches of FP32 target terms."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Mapping

import torch

from physics1 import (
    PhysicsConfig, build_metric, parse_state, grad_geo_scalar, divergence_geo,
    time_diff, neutral_hydrostatic_operator, ipe_momentum_operator,
    collect_weak_physics_operators,
)

class _FrameCache:
    def __init__(self):
        self.items = OrderedDict()
        self.bytes = 0

    def clear(self):
        self.items.clear()
        self.bytes = 0

    def trim(self, limit):
        while self.items and self.bytes > limit:
            _, old = self.items.popitem(last=False)
            self.bytes -= _payload_bytes(old)

    def get(self, key):
        value = self.items.get(key)
        if value is not None:
            self.items.move_to_end(key)
        return value

    def put(self, key, value, limit):
        size = _payload_bytes(value)
        if size > limit:
            return
        old = self.items.pop(key, None)
        if old is not None:
            self.bytes -= _payload_bytes(old)
        # Evict before insertion so the retained cache stays within its budget.
        self.trim(limit - size)
        self.items[key] = value
        self.bytes += size


def _payload_bytes(payload):
    return sum(value.numel() * value.element_size() for value in payload)


_GPU_CACHE = _FrameCache()
_CPU_CACHE = _FrameCache()
_STATS = dict(hits=0, misses=0, disk_hits=0, cpu_hits=0, gpu_hits=0)
_CODE_VERSION = hashlib.sha256(
    Path(__file__).read_bytes() + Path(__file__).with_name("physics1.py").read_bytes()
).hexdigest()


def clear_target_physics_cache():
    _GPU_CACHE.clear()
    _CPU_CACHE.clear()
    _STATS.update(hits=0, misses=0, disk_hits=0, cpu_hits=0, gpu_hits=0)


def target_physics_cache_info():
    keys = set(_CPU_CACHE.items)
    keys.update(key[1] for key in _GPU_CACHE.items)
    return dict(_STATS, frames=len(keys), bytes=_CPU_CACHE.bytes + _GPU_CACHE.bytes,
                cpu_bytes=_CPU_CACHE.bytes, gpu_bytes=_GPU_CACHE.bytes)


def _axis(value, axis, ref):
    value = value.to(device=ref.device, dtype=ref.dtype)
    if value.dim() == 1:
        value = value.unsqueeze(0).expand(ref.shape[0], -1)
    shape = [value.shape[0], 1, 1, 1, 1, 1]
    shape[axis] = value.shape[1]
    return value.reshape(shape)


def prepare_physics_metrics(state, cond, cfg):
    if not cfg.reuse_physics_geometry:
        return tuple(build_metric(state[branch], cond, branch, cfg) for branch in ("wam", "ipe"))
    metrics = []
    for branch in ("wam", "ipe"):
        ref = state[branch]
        lat = _axis(cond["lat_deg"], 4, ref) * (torch.pi / 180.)
        lon = _axis(cond["lon_deg"], 5, ref) * (torch.pi / 180.)
        seconds = _axis(cond["time_hours"], 2, ref) * 3600.
        if branch == "wam":
            h = cond["wam_height_m"].to(device=ref.device, dtype=ref.dtype)
            if h.dim() == 5:
                h = h.unsqueeze(1)
        else:
            h = _axis(cond["ipe_alt_m"], 3, ref)
        metrics.append(dict(h=h, r=cfg.earth_radius_m + h, lat=lat, lon=lon,
                            time=seconds, coslat=torch.cos(lat).abs().clamp_min(1.e-6)))
    return tuple(metrics)


def _advection(log_field, velocity, metric, cfg):
    gr, glat, glon = grad_geo_scalar(log_field, metric, cfg.eps)
    return velocity[:, 0:1] * gr + velocity[:, 1:2] * glat + velocity[:, 2:3] * glon


def _spatial_parts(state, cond, cfg):
    parsed = parse_state(state, cfg)
    wm, im = prepare_physics_metrics(state, cond, cfg)
    log_rho = torch.log(parsed["rho_n"].clamp_min(1.e-30))
    log_tn = torch.log(parsed["Tn"].clamp_min(cfg.density_floor))
    log_ne = torch.log(parsed["Ne"].clamp_min(cfg.density_floor))
    log_te = torch.log(parsed["Te"].clamp_min(cfg.density_floor))
    # Cache individual addends to preserve the operators' floating-point evaluation order.
    wam = torch.cat((neutral_hydrostatic_operator(parsed, wm, cfg), log_rho,
                     _advection(log_rho, parsed["Vn"], wm, cfg),
                     divergence_geo(parsed["Vn"], wm, cfg.eps), log_tn,
                     _advection(log_tn, parsed["Vn"], wm, cfg)), dim=1)
    ipe = torch.cat((ipe_momentum_operator(parsed, im, cfg), log_ne,
                     _advection(log_ne, parsed["Vexb"], im, cfg),
                     divergence_geo(parsed["Vexb"], im, cfg.eps), log_te,
                     _advection(log_te, parsed["Vexb"], im, cfg)), dim=1)
    return wam, ipe


def _row_conditions(cond, row, indices):
    result = {}
    for key in ("lat_deg", "lon_deg", "ipe_alt_m", "time_hours"):
        value = cond[key]
        value = value[row:row + 1] if value.dim() == 2 else value.unsqueeze(0)
        result[key] = value[:, indices] if key == "time_hours" else value
    height = cond["wam_height_m"]
    height = height[:1] if height.shape[0] == 1 else height[row:row + 1]
    result["wam_height_m"] = height[:, indices] if height.dim() == 5 else height[:, :, indices]
    return result


def _host_payload(payload, pin_memory):
    # Own each frame's storage; a view must not retain a complete GPU chunk.
    return tuple(torch.empty(value.shape, dtype=value.dtype, device="cpu",
                             pin_memory=pin_memory).copy_(value) for value in payload)


def _disk_path(directory, logical_key):
    digest = hashlib.sha256(repr(logical_key).encode("utf-8")).hexdigest()
    return Path(directory) / digest[:2] / (digest + ".pt")


def _save(path, logical_key, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(dict(key=logical_key, wam=payload[0].cpu(), ipe=payload[1].cpu()), temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@torch.no_grad()
def collect_target_operators(target, cond, cfg, metrics=None, cache_tag=(), *, assemble=True):
    ids = cond.get("physics_frame_ids")
    tokens = cond.get("physics_cache_token")
    gpu_limit = max(0, int(cfg.target_cache_max_gb * (1024 ** 3)))
    cpu_limit = max(0, int(cfg.target_cache_cpu_max_gb * (1024 ** 3)))
    _GPU_CACHE.trim(gpu_limit if cfg.cache_target_operators else 0)
    _CPU_CACHE.trim(cpu_limit if cfg.cache_target_operators else 0)
    enabled = cfg.cache_target_operators and (gpu_limit > 0 or cpu_limit > 0 or cfg.target_cache_directory)
    if not enabled or ids is None or tokens is None:
        if not assemble:
            raise ValueError("Precomputation requires cache identities and an enabled cache destination.")
        return collect_weak_physics_operators(target, cond, cfg, metrics=metrics)
    if ids.device.type != "cpu" or tokens.device.type != "cpu":
        raise ValueError("Physics cache identities must remain on CPU.")
    if ids.dtype != torch.int64 or tokens.dtype != torch.int64:
        raise ValueError("Physics cache identities must use int64 without floating-point rounding.")
    if metrics is None and assemble:
        metrics = prepare_physics_metrics(target, cond, cfg)
    frame_ids, namespaces = ids.tolist(), tokens.reshape(-1).tolist()
    if len(namespaces) != target["wam"].shape[0] or len(frame_ids) != target["wam"].shape[0] or any(len(row) != target["wam"].shape[2] for row in frame_ids):
        raise ValueError("Physics cache identities do not match the target window.")
    signature = tuple((key, repr(value)) for key, value in vars(cfg).items()
                      if key not in ("reuse_physics_geometry", "cache_target_operators")
                      and not key.startswith("target_cache_"))
    device = target["wam"].device
    pin_memory = cfg.target_cache_pin_memory and device.type == "cuda"
    chunk_frames = max(1, int(cfg.target_cache_chunk_frames))
    # Allocate once, avoiding frame clones followed by two levels of stacking.
    if assemble:
        w, i = (target[branch].new_empty((value.shape[0], 6, value.shape[2], *value.shape[3:]))
                for branch, value in (("wam", target["wam"]), ("ipe", target["ipe"])))

    def copy_frame(payload, row, position):
        if assemble:
            w[row, :, position].copy_(payload[0], non_blocking=True)
            i[row, :, position].copy_(payload[1], non_blocking=True)

    def remember(key, logical, payload):
        size = _payload_bytes(payload)
        if gpu_limit >= size and device.type == "cuda":
            resident = tuple(value.to(device=device, copy=True, memory_format=torch.contiguous_format)
                             for value in payload)
            _GPU_CACHE.put(key, resident, gpu_limit)
        if cpu_limit >= size:
            resident = _host_payload(payload, pin_memory)
            _CPU_CACHE.put(logical, resident, cpu_limit)

    for row, indices in enumerate(frame_ids):
        missing, logical_keys = [], []
        for position, frame in enumerate(indices):
            logical = (_CODE_VERSION, str(torch.__version__), device.type,
                       namespaces[row], frame, tuple(target["wam"].shape[3:]),
                       tuple(target["ipe"].shape[3:]), str(target["wam"].dtype), signature, cache_tag)
            key = (str(device), logical)
            logical_keys.append((key, logical))
            payload = _GPU_CACHE.get(key)
            if payload is not None:
                _STATS["gpu_hits"] += 1
                _STATS["hits"] += 1
            else:
                payload = _CPU_CACHE.get(logical)
                if payload is not None:
                    _STATS["cpu_hits"] += 1
                    _STATS["hits"] += 1
            if payload is None and cfg.target_cache_directory:
                path = _disk_path(cfg.target_cache_directory, logical)
                if path.is_file():
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    if saved["key"] != logical:
                        raise ValueError(f"Physics cache identity mismatch: {path}")
                    if (tuple(saved["wam"].shape) != (6, *target["wam"].shape[3:])
                            or tuple(saved["ipe"].shape) != (6, *target["ipe"].shape[3:])
                            or saved["wam"].dtype != target["wam"].dtype
                            or saved["ipe"].dtype != target["ipe"].dtype):
                        raise ValueError(f"Physics cache shape/dtype mismatch: {path}")
                    payload = (saved["wam"], saved["ipe"])
                    remember(key, logical, payload)
                    payload = _CPU_CACHE.get(logical) or _GPU_CACHE.get(key) or payload
                    _STATS["disk_hits"] += 1
            if payload is None:
                missing.append(position)
                _STATS["misses"] += 1
            else:
                copy_frame(payload, row, position)
        for start in range(0, len(missing), chunk_frames):
            positions = missing[start:start + chunk_frames]
            selected = {branch: value[row:row + 1, :, positions] for branch, value in target.items()}
            parts_w, parts_i = _spatial_parts(selected, _row_conditions(cond, row, positions), cfg)
            for offset, position in enumerate(positions):
                payload = (parts_w[0, :, offset], parts_i[0, :, offset])
                copy_frame(payload, row, position)
                key, logical = logical_keys[position]
                remember(key, logical, payload)
                if cfg.target_cache_directory:
                    host = _CPU_CACHE.get(logical)
                    _save(_disk_path(cfg.target_cache_directory, logical), logical,
                          host if host is not None else payload)
            del selected, parts_w, parts_i, payload
    if not assemble:
        return {}
    wm, im = metrics
    scale = cfg.weak_transport_time_scale_s
    # Temporal derivatives use this exact window, preserving one-sided boundaries.
    return dict(
        neutral_hydrostatic=w[:, 0:1],
        neutral_continuity=scale * (time_diff(w[:, 1:2], wm, cfg.eps) + w[:, 2:3] + w[:, 3:4]),
        neutral_temperature=scale * (time_diff(w[:, 4:5], wm, cfg.eps) + w[:, 5:6]),
        ipe_exb_transport=scale * (time_diff(i[:, 1:2], im, cfg.eps) + i[:, 2:3] + i[:, 3:4]),
        ipe_momentum=i[:, 0:1],
        ipe_temperature=scale * (time_diff(i[:, 4:5], im, cfg.eps) + i[:, 5:6]),
    )
