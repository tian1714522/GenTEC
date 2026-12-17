"""
Physics residuals for a WAM-IPE dual-branch, OMNI-strong conditional diffusion model.

Design assumptions
------------------
1. The WAM branch predicts exactly the 7 wam10 voxel variables:
   [temp_neutral, O_Density, O2_Density, N2_Density, u_neutral, v_neutral, w_neutral].
2. The IPE branch predicts exactly the 10 ipe10 voxel variables:
   [O_plus_density, H_plus_density, He_plus_density, N_plus_density, N2_plus_density,
    ion_temperature, electron_temperature, eastward_exb_velocity, northward_exb_velocity,
    upward_exb_velocity].
3. WAM and IPE are kept on their native vertical grids. WAM uses a 3-D height field
   wam_height_m(t,z,y,x), whereas IPE uses a 1-D altitude axis ipe_alt_m(z).
4. OMNI forcing is a strong dependency: the required fields must be present. Missing values
   may be masked/filled in train.py, but the field names must exist in cond.

All physics residuals operate in PHYSICAL units, not normalized model space.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


@dataclass
class PhysicsConfig:
    eps: float = 1e-8
    softplus_beta: float = 1.0
    use_softplus: bool = True

    # Constants
    kB: float = 1.380649e-23
    g0: float = 9.80665
    earth_radius_m: float = 6_371_000.0
    earth_rotation_rate: float = 7.2921159e-5
    amu: float = 1.66053906660e-27
    m_O: float = 16.0 * 1.66053906660e-27
    m_O2: float = 32.0 * 1.66053906660e-27
    m_N2: float = 28.0 * 1.66053906660e-27
    m_H: float = 1.0 * 1.66053906660e-27
    m_He: float = 4.0 * 1.66053906660e-27
    m_N: float = 14.0 * 1.66053906660e-27

    # Transport coefficients used as effective regularization closures.
    neutral_diffusivity: float = 50.0
    neutral_thermal_conductivity: float = 2.0e-2
    neutral_viscosity: float = 2.0e-2
    plasma_diffusivity: float = 10.0
    ion_thermal_conductivity: float = 5.0e-3
    electron_thermal_conductivity: float = 8.0e-3
    cp_n: float = 900.0

    # Chemistry proxy coefficients.
    recomb_coeff: float = 3.0e-13
    linear_loss: float = 2.0e-5
    ion_drag_coeff: float = 1.0e-5
    photo_rate_O: float = 1.0
    photo_rate_O2: float = 0.5
    photo_rate_N2: float = 0.25

    # Optional weak feedback coefficient for IPE -> WAM ion drag.
    # If enabled, IPE ExB drift and ion densities are interpolated back to WAM.
    use_bidirectional_ion_drag: bool = False
    bidirectional_drag_coeff: float = 1.0e-16
    density_floor: float = 1.0

    # Characteristic time used to nondimensionalize the known ExB transport
    # operator. The current WAM-IPE training cadence is 10 min = 600 s.
    weak_transport_time_scale_s: float = 600.0

    # Physics geometry and target-cache settings.
    reuse_physics_geometry: bool = True
    cache_target_operators: bool = True
    target_cache_max_gb: float = 0.0  # GPU residency; leave room for forward/backward.
    target_cache_directory: str | None = None  # Optional persistent per-frame cache.
    target_cache_cpu_max_gb: float = 0.5  # Bounded FP32 host cache, per process.
    target_cache_chunk_frames: int = 4  # Bound spatial-term workspace on cache misses.
    target_cache_pin_memory: bool = True

    # Required OMNI fields.
    omni_scalar_names: Tuple[str, ...] = (
        "f107", "sunspot_rz", "kp_x10", "ap", "dst", "ae", "year", "day", "hour"
    )
    omni_seq_names: Tuple[str, ...] = (
        "bz_gsm", "by_gsm", "flow_speed", "proton_density", "flow_pressure", "electric_field"
    )

    wam_channels: Tuple[str, ...] = (
        "temp_neutral", "O_Density", "O2_Density", "N2_Density",
        "u_neutral", "v_neutral", "w_neutral",
    )
    ipe_channels: Tuple[str, ...] = (
        "O_plus_density", "H_plus_density", "He_plus_density", "N_plus_density", "N2_plus_density",
        "ion_temperature", "electron_temperature", "eastward_exb_velocity", "northward_exb_velocity", "upward_exb_velocity",
    )
    ion_species: Tuple[str, ...] = (
        "Oplus", "Hplus", "Heplus", "Nplus", "N2plus"
    )


# -----------------------------------------------------------------------------
# Shape and numeric helpers
# -----------------------------------------------------------------------------


def _ensure_6d(x: Tensor, name: str) -> Tensor:
    if not torch.is_tensor(x) or x.dim() != 6:
        raise ValueError(f"{name} must be [B,C,T,Z,Y,X], got {type(x)} {getattr(x, 'shape', None)}")
    return x


def _ensure_6d_vector(x: Tensor, name: str) -> Tensor:
    x = _ensure_6d(x, name)
    if x.shape[1] != 3:
        raise ValueError(f"{name} must have 3 channels, got {x.shape}")
    return x


def _safe_div(num: Tensor, den: Tensor, eps: float) -> Tensor:
    sign = torch.where(den >= 0, torch.ones_like(den), -torch.ones_like(den))
    den_safe = torch.where(den.abs() < eps, sign * eps, den)
    return num / den_safe


def make_positive(x: Tensor, cfg: PhysicsConfig) -> Tensor:
    """Map density/temperature-like predictions to positive physical values."""
    if cfg.use_softplus:
        return F.softplus(x, beta=cfg.softplus_beta) + cfg.eps
    return x.clamp_min(cfg.eps)


# -----------------------------------------------------------------------------
# Native-grid metrics
# -----------------------------------------------------------------------------


def _broadcast_1d_axis(arr: Tensor, ref: Tensor, axis: str) -> Tensor:
    """Broadcast a [N] or [B,N] coordinate to [B,1,T,Z,Y,X]."""
    B, _, T, Z, Y, X = ref.shape
    arr = arr.to(device=ref.device, dtype=ref.dtype)
    if arr.dim() == 1:
        arr = arr.unsqueeze(0).repeat(B, 1)
    if arr.dim() != 2 or arr.shape[0] != B:
        raise ValueError(f"Axis {axis} coordinate must be [N] or [B,N], got {arr.shape}")

    if axis == "time":
        return arr[:, None, :, None, None, None].expand(B, 1, T, Z, Y, X)
    if axis == "z":
        return arr[:, None, None, :, None, None].expand(B, 1, T, Z, Y, X)
    if axis == "y":
        return arr[:, None, None, None, :, None].expand(B, 1, T, Z, Y, X)
    if axis == "x":
        return arr[:, None, None, None, None, :].expand(B, 1, T, Z, Y, X)
    raise ValueError(axis)


def _build_wam_height(ref: Tensor, cond: Mapping[str, Tensor]) -> Tensor:
    h = cond.get("wam_height_m")
    if h is None:
        raise ValueError("cond must contain wam_height_m for WAM native grid")
    if h.dim() == 5:
        h = h.unsqueeze(1)
    h = _ensure_6d(h, "wam_height_m").to(device=ref.device, dtype=ref.dtype)
    return h


def _build_ipe_alt(ref: Tensor, cond: Mapping[str, Tensor]) -> Tensor:
    alt = cond.get("ipe_alt_m")
    if alt is None:
        raise ValueError("cond must contain ipe_alt_m for IPE native grid")
    return _broadcast_1d_axis(alt, ref, "z")


def build_metric(ref: Tensor, cond: Mapping[str, Tensor], branch: str, cfg: PhysicsConfig) -> Dict[str, Tensor]:
    """Build spherical coordinate metric on WAM or IPE native grid."""
    ref = _ensure_6d(ref, "ref")
    for key in ("lat_deg", "lon_deg", "time_hours"):
        if key not in cond:
            raise ValueError(f"cond must contain {key}")

    lat = _broadcast_1d_axis(cond["lat_deg"], ref, "y") * (torch.pi / 180.0)
    lon = _broadcast_1d_axis(cond["lon_deg"], ref, "x") * (torch.pi / 180.0)
    time_s = _broadcast_1d_axis(cond["time_hours"], ref, "time") * 3600.0

    if branch == "wam":
        h = _build_wam_height(ref, cond)
    elif branch == "ipe":
        h = _build_ipe_alt(ref, cond)
    else:
        raise ValueError(branch)

    r = cfg.earth_radius_m + h
    coslat = torch.cos(lat).abs().clamp_min(1e-6)
    return {"h": h, "r": r, "lat": lat, "lon": lon, "time": time_s, "coslat": coslat}


def valid_vertical_mask(metric: Mapping[str, Tensor], min_abs_dh: float = 1.0) -> Tensor:
    """Mask columns where vertical coordinate has usable spacing.

    This does not train height, but it prevents pathological residuals in columns where the
    native height coordinate is constant or numerically degenerate.
    """
    h = metric["h"]
    if h.shape[3] < 2:
        return torch.ones_like(h)
    dh = h[:, :, :, 1:] - h[:, :, :, :-1]
    good = (dh.abs() > min_abs_dh).float()
    # Broadcast level-interface validity back to cell centers.
    mask = torch.ones_like(h)
    mask[:, :, :, 1:] *= good
    mask[:, :, :, :-1] *= good
    return mask


def diff_coord(x: Tensor, coord: Tensor, dim: int, eps: float) -> Tensor:
    """Finite difference with the real coordinate as denominator.

    Works for increasing or decreasing coordinates. Degenerate spacing is protected by eps.
    """
    x = _ensure_6d(x, "x")
    coord = _ensure_6d(coord, "coord")
    n = x.shape[dim]
    out = torch.zeros_like(x)
    if n <= 1:
        return out

    # Interior central difference.
    if n >= 3:
        slc = [slice(None)] * x.dim()
        slp = [slice(None)] * x.dim()
        slm = [slice(None)] * x.dim()
        slc[dim] = slice(1, n - 1)
        slp[dim] = slice(2, n)
        slm[dim] = slice(0, n - 2)
        out[tuple(slc)] = _safe_div(x[tuple(slp)] - x[tuple(slm)], coord[tuple(slp)] - coord[tuple(slm)], eps)

    # Boundaries: one-sided difference.
    s0 = [slice(None)] * x.dim(); s1 = [slice(None)] * x.dim()
    s0[dim] = 0; s1[dim] = 1
    out[tuple(s0)] = _safe_div(x[tuple(s1)] - x[tuple(s0)], coord[tuple(s1)] - coord[tuple(s0)], eps)

    se = [slice(None)] * x.dim(); sp = [slice(None)] * x.dim()
    se[dim] = n - 1; sp[dim] = n - 2
    out[tuple(se)] = _safe_div(x[tuple(se)] - x[tuple(sp)], coord[tuple(se)] - coord[tuple(sp)], eps)
    return out


def grad_geo_scalar(x: Tensor, metric: Mapping[str, Tensor], eps: float) -> Tuple[Tensor, Tensor, Tensor]:
    """Spherical gradient: [du/dr, (1/r)du/dlat, (1/(r coslat))du/dlon]."""
    dr = diff_coord(x, metric["h"], 3, eps)
    dlat = diff_coord(x, metric["lat"], 4, eps)
    dlon = diff_coord(x, metric["lon"], 5, eps)
    r = metric["r"].clamp_min(eps)
    glat = dlat / r
    glon = dlon / (r * metric["coslat"]).clamp_min(eps)
    return dr, glat, glon


def time_diff(x: Tensor, metric: Mapping[str, Tensor], eps: float) -> Tensor:
    return diff_coord(x, metric["time"], 2, eps)


def divergence_geo(v: Tensor, metric: Mapping[str, Tensor], eps: float) -> Tensor:
    """Spherical divergence for vector components ordered as [radial, latitudinal, longitudinal]."""
    v = _ensure_6d_vector(v, "v")
    r = metric["r"].clamp_min(eps)
    coslat = metric["coslat"].clamp_min(eps)
    vr, vlat, vlon = v[:, 0:1], v[:, 1:2], v[:, 2:3]
    term_r = diff_coord((r ** 2) * vr, metric["h"], 3, eps) / (r ** 2).clamp_min(eps)
    term_lat = diff_coord(vlat * coslat, metric["lat"], 4, eps) / (r * coslat).clamp_min(eps)
    term_lon = diff_coord(vlon, metric["lon"], 5, eps) / (r * coslat).clamp_min(eps)
    return term_r + term_lat + term_lon


# -----------------------------------------------------------------------------
# State parsing
# -----------------------------------------------------------------------------


def parse_state(pred: Mapping[str, Tensor], cfg: PhysicsConfig) -> Dict[str, Tensor]:
    """Parse physical-space predictions into named WAM/IPE variables and derived fields."""
    wam = _ensure_6d(pred["wam"], "pred['wam']")
    ipe = _ensure_6d(pred["ipe"], "pred['ipe']")
    if wam.shape[1] != 7 or ipe.shape[1] != 10:
        raise ValueError(f"Expected WAM 7 channels and IPE 10 channels; got {wam.shape[1]}, {ipe.shape[1]}")

    Tn = make_positive(wam[:, 0:1], cfg)
    O = make_positive(wam[:, 1:2], cfg)
    O2 = make_positive(wam[:, 2:3], cfg)
    N2 = make_positive(wam[:, 3:4], cfg)
    u = wam[:, 4:5]
    v = wam[:, 5:6]
    w = wam[:, 6:7]
    # Convert east/north/up into radial/lat/lon order used by the geometry operators.
    Vn = torch.cat([w, v, u], dim=1)
    rho_n = cfg.m_O * O + cfg.m_O2 * O2 + cfg.m_N2 * N2

    Oplus = make_positive(ipe[:, 0:1], cfg)
    Hplus = make_positive(ipe[:, 1:2], cfg)
    Heplus = make_positive(ipe[:, 2:3], cfg)
    Nplus = make_positive(ipe[:, 3:4], cfg)
    N2plus = make_positive(ipe[:, 4:5], cfg)
    Ti = make_positive(ipe[:, 5:6], cfg)
    Te = make_positive(ipe[:, 6:7], cfg)
    east = ipe[:, 7:8]
    north = ipe[:, 8:9]
    up = ipe[:, 9:10]
    Vexb = torch.cat([up, north, east], dim=1)
    Ne = Oplus + Hplus + Heplus + Nplus + N2plus

    return {
        "Tn": Tn, "O": O, "O2": O2, "N2": N2, "u": u, "v": v, "w": w,
        "Vn": Vn, "rho_n": rho_n,
        "Oplus": Oplus, "Hplus": Hplus, "Heplus": Heplus, "Nplus": Nplus, "N2plus": N2plus,
        "Ti": Ti, "Te": Te, "east_exb": east, "north_exb": north, "up_exb": up,
        "Vexb": Vexb, "Ne": Ne,
    }


def neutral_pressure(state: Mapping[str, Tensor], cfg: PhysicsConfig) -> Tensor:
    return cfg.kB * state["Tn"] * (state["O"] + state["O2"] + state["N2"])


# -----------------------------------------------------------------------------
# Minimal weak-physics operators
# -----------------------------------------------------------------------------
# These operators use quantities available in the exported WAM-IPE state.
# The loss matches each predicted operator value to its clean WAM-IPE target value.


def neutral_hydrostatic_operator(
    state: Mapping[str, Tensor],
    metric: Mapping[str, Tensor],
    cfg: PhysicsConfig,
) -> Tensor:
    """Dimensionless WAM hydrostatic-balance operator.

    H * d(log p)/dh + 1 would be zero for exact hydrostatic balance, where
    H = k_B T / (m_bar g).  The operator is invariant to a common multiplicative
    rescaling of O/O2/N2 density, which prevents the physics term from reducing
    itself simply by suppressing the neutral-density amplitude.

    We do NOT force this operator to zero in the training loss.  Because the
    exported state contains only O/O2/N2 and is a discretized model output, the
    prediction is matched to the operator evaluated on the clean WAM target.
    """
    n_total = (state["O"] + state["O2"] + state["N2"]).clamp_min(cfg.density_floor)
    rho = state["rho_n"].clamp_min(1.0e-30)
    m_bar = (rho / n_total).clamp_min(1.0e-30)

    r = metric["r"].clamp_min(cfg.earth_radius_m)
    g = cfg.g0 * (cfg.earth_radius_m / r).pow(2)
    scale_height = cfg.kB * state["Tn"] / (m_bar * g).clamp_min(1.0e-30)

    p = neutral_pressure(state, cfg).clamp_min(1.0e-30)
    dlogp_dh = diff_coord(torch.log(p), metric["h"], 3, cfg.eps)
    return (scale_height * dlogp_dh + 1.0) * valid_vertical_mask(metric)


def ipe_exb_transport_operator(
    state: Mapping[str, Tensor],
    metric: Mapping[str, Tensor],
    cfg: PhysicsConfig,
) -> Tensor:
    """Dimensionless known part of IPE plasma continuity.

    From the available state we can evaluate only the ExB transport part:

        (1/N) [dN/dt + div(N V_ExB)]
      = d(log N)/dt + V_ExB . grad(log N) + div(V_ExB).

    Field-aligned transport, production/recombination and other unresolved terms
    are intentionally absent.  Therefore this operator must NOT be driven to
    zero.  loss.py matches prediction and clean-target operator values instead.

    Using log N makes the operator invariant to a common multiplicative scaling
    of all five ion densities, avoiding the low-density shortcut present in the
    old physical-space continuity residuals.
    """
    log_ne = torch.log(state["Ne"].clamp_min(cfg.density_floor))
    dlogn_dt = time_diff(log_ne, metric, cfg.eps)
    gr, glat, glon = grad_geo_scalar(log_ne, metric, cfg.eps)
    v = state["Vexb"]
    advection = v[:, 0:1] * gr + v[:, 1:2] * glat + v[:, 2:3] * glon
    div_v = divergence_geo(v, metric, cfg.eps)
    return cfg.weak_transport_time_scale_s * (dlogn_dt + advection + div_v)


def neutral_continuity_operator(
    state: Mapping[str, Tensor],
    metric: Mapping[str, Tensor],
    cfg: PhysicsConfig,
) -> Tensor:
    """Dimensionless neutral mass-continuity operator (log flux divergence).

    Computes (1/rho_n)[d rho_n/dt + div(rho_n V_n)] in log form:
        d(log rho_n)/dt + V_n . grad(log rho_n) + div(V_n).

    The exported state only resolves O/O2/N2, so this partial mass is not
    conserved once He/H and chemistry are missing.  The operator is therefore
    matched to the clean target, not driven to zero.
    """
    log_rho = torch.log(state["rho_n"].clamp_min(1.0e-30))
    dlogrho_dt = time_diff(log_rho, metric, cfg.eps)
    gr, glat, glon = grad_geo_scalar(log_rho, metric, cfg.eps)
    v = state["Vn"]
    advection = v[:, 0:1] * gr + v[:, 1:2] * glat + v[:, 2:3] * glon
    div_v = divergence_geo(v, metric, cfg.eps)
    return cfg.weak_transport_time_scale_s * (dlogrho_dt + advection + div_v)


def neutral_temperature_operator(
    state: Mapping[str, Tensor],
    metric: Mapping[str, Tensor],
    cfg: PhysicsConfig,
) -> Tensor:
    """Dimensionless neutral temperature transport operator (log material derivative).

    Computes d(log Tn)/dt + Vn . grad(log Tn).  Heating/cooling and thermal
    conduction are left unresolved and absorbed by the matched target value.
    """
    log_t = torch.log(state["Tn"].clamp_min(cfg.density_floor))
    dlogt_dt = time_diff(log_t, metric, cfg.eps)
    gr, glat, glon = grad_geo_scalar(log_t, metric, cfg.eps)
    v = state["Vn"]
    advection = v[:, 0:1] * gr + v[:, 1:2] * glat + v[:, 2:3] * glon
    return cfg.weak_transport_time_scale_s * (dlogt_dt + advection)


def ipe_momentum_operator(
    state: Mapping[str, Tensor],
    metric: Mapping[str, Tensor],
    cfg: PhysicsConfig,
) -> Tensor:
    """Dimensionless IPE field-aligned momentum operator (diffusive equilibrium).

    H_p * d(log Ne)/dh + 1 = 0 at diffusive equilibrium, where
    H_p = k_B (Ti + Te) / (m_i g) is the plasma scale height and m_i is the
    mean ion mass.  This is the plasma analogue of the neutral hydrostatic
    operator; the radial form ignores the magnetic dip angle.
    """
    ne = state["Ne"].clamp_min(cfg.density_floor)
    tp = state["Ti"].clamp_min(cfg.density_floor) + state["Te"].clamp_min(cfg.density_floor)
    m_i = (
        cfg.m_O * state["Oplus"]
        + cfg.m_H * state["Hplus"]
        + cfg.m_He * state["Heplus"]
        + cfg.m_N * state["Nplus"]
        + cfg.m_N2 * state["N2plus"]
    ) / ne

    r = metric["r"].clamp_min(cfg.earth_radius_m)
    g = cfg.g0 * (cfg.earth_radius_m / r).pow(2)
    scale_height = cfg.kB * tp / (m_i * g).clamp_min(1.0e-30)

    dlogne_dh = diff_coord(torch.log(ne), metric["h"], 3, cfg.eps)
    return (scale_height * dlogne_dh + 1.0) * valid_vertical_mask(metric)


def ipe_temperature_operator(
    state: Mapping[str, Tensor],
    metric: Mapping[str, Tensor],
    cfg: PhysicsConfig,
) -> Tensor:
    """Dimensionless IPE electron-temperature transport operator (log material derivative).

    Computes d(log Te)/dt + V_ExB . grad(log Te).  Heating/cooling and
    field-aligned conduction are left unresolved and absorbed by the matched
    target value.
    """
    log_te = torch.log(state["Te"].clamp_min(cfg.density_floor))
    dlogte_dt = time_diff(log_te, metric, cfg.eps)
    gr, glat, glon = grad_geo_scalar(log_te, metric, cfg.eps)
    v = state["Vexb"]
    advection = v[:, 0:1] * gr + v[:, 1:2] * glat + v[:, 2:3] * glon
    return cfg.weak_transport_time_scale_s * (dlogte_dt + advection)


def collect_weak_physics_operators(
    pred: Mapping[str, Tensor],
    cond: Mapping[str, Tensor],
    cfg: PhysicsConfig,
    metrics: Tuple[Mapping[str, Tensor], Mapping[str, Tensor]] | None = None,
) -> Dict[str, Tensor]:
    """Evaluate the six data-closed operators used by the weak-physics loss.

    Neutral: hydrostatic (momentum), mass continuity, temperature.
    Ionosphere: ExB transport (continuity), diffusive equilibrium (momentum),
    electron temperature.
    """
    state = parse_state(pred, cfg)
    if metrics is None:
        from physics_acceleration import prepare_physics_metrics
        metrics = prepare_physics_metrics(pred, cond, cfg)
    wam_metric, ipe_metric = metrics
    return {
        "neutral_hydrostatic": neutral_hydrostatic_operator(state, wam_metric, cfg),
        "neutral_continuity": neutral_continuity_operator(state, wam_metric, cfg),
        "neutral_temperature": neutral_temperature_operator(state, wam_metric, cfg),
        "ipe_exb_transport": ipe_exb_transport_operator(state, ipe_metric, cfg),
        "ipe_momentum": ipe_momentum_operator(state, ipe_metric, cfg),
        "ipe_temperature": ipe_temperature_operator(state, ipe_metric, cfg),
    }


# -----------------------------------------------------------------------------
# GNSS-GIM observation operator and column-null utilities
# -----------------------------------------------------------------------------
# IGS-GIM supplies a column-integrated GNSS observation.


def altitude_dh(alt_m: Tensor, ref: Tensor | None = None) -> Tensor:
    """Finite-volume altitude weights for TEC integration.

    Parameters
    ----------
    alt_m:
        [Z] or [B,Z] IPE altitude in meters.
    ref:
        Optional reference [B,C,T,Z,Y,X]. If provided, the output is shaped as
        [B,1,1,Z,1,1], broadcastable to ref and to Ne [B,1,T,Z,Y,X].
    """
    alt = alt_m
    if ref is not None:
        alt = alt.to(device=ref.device, dtype=ref.dtype)
    if alt.dim() == 1:
        dh = torch.zeros_like(alt)
        if alt.numel() == 1:
            dh[:] = 1.0
        else:
            dh[1:-1] = 0.5 * (alt[2:] - alt[:-2]).abs()
            dh[0] = (alt[1] - alt[0]).abs()
            dh[-1] = (alt[-1] - alt[-2]).abs()
        if ref is None:
            return dh
        B = ref.shape[0]
        return dh[None, None, None, :, None, None].expand(B, 1, 1, dh.numel(), 1, 1)
    if alt.dim() == 2:
        B, Z = alt.shape
        dh = torch.zeros_like(alt)
        if Z == 1:
            dh[:] = 1.0
        else:
            dh[:, 1:-1] = 0.5 * (alt[:, 2:] - alt[:, :-2]).abs()
            dh[:, 0] = (alt[:, 1] - alt[:, 0]).abs()
            dh[:, -1] = (alt[:, -1] - alt[:, -2]).abs()
        if ref is None:
            return dh
        return dh[:, None, None, :, None, None]
    raise ValueError(f"alt_m must be [Z] or [B,Z], got {alt_m.shape}")


def compute_tec_from_ne(ne: Tensor, alt_m: Tensor, target_unit: str = "TECU") -> Tensor:
    """Compute vertical TEC from electron density.

    ne: [B,1,T,Z,Y,X] in electrons/m^3.
    alt_m: [Z] or [B,Z] in meters.
    output: [B,1,T,Y,X] in TECU by default.
    """
    ne = _ensure_6d(ne, "ne")
    ne = ne.to(device=ne.device, dtype=ne.dtype)
    dh = altitude_dh(alt_m, ne).to(device=ne.device, dtype=ne.dtype)
    tec = (ne * dh).sum(dim=3)
    if target_unit.lower() == "tecu":
        return tec / 1.0e16
    if target_unit.lower() in ("electron_per_m2", "e_per_m2", "m-2"):
        return tec
    raise ValueError(f"Unknown TEC unit: {target_unit}")


def compute_tec_from_ipe(ipe: Tensor, alt_m: Tensor, target_unit: str = "TECU") -> Tensor:
    """Compute vertical TEC from IPE ion-density channels.

    ipe: [B,10,T,Z,Y,X]. output [B,1,T,Y,X].
    """
    ipe = _ensure_6d(ipe, "ipe")
    ne = ipe[:, 0:5].clamp_min(0.0).sum(dim=1, keepdim=True)
    return compute_tec_from_ne(ne, alt_m, target_unit=target_unit)



def compute_tec_delta_from_ipe_delta(ipe_delta: Tensor, alt_m: Tensor, target_unit: str = "TECU") -> Tensor:
    """Compute TEC change from an IPE density delta field.

    Unlike ``compute_tec_from_ipe``, this function does NOT clamp ion channels
    to non-negative values, because a correction field may legitimately contain
    positive and negative density changes.
    """
    ipe_delta = _ensure_6d(ipe_delta, "ipe_delta")
    dne = ipe_delta[:, 0:5].sum(dim=1, keepdim=True)
    return compute_tec_from_ne(dne, alt_m, target_unit=target_unit)


def column_residual_tecu(ipe: Tensor, tec_gim: Tensor, alt_m: Tensor) -> Tensor:
    """TEC(predicted IPE) - TEC_GIM, in TECU, as [B,1,T,Y,X]."""
    pred = compute_tec_from_ipe(ipe, alt_m, target_unit="TECU")
    target = tec_gim.to(device=pred.device, dtype=pred.dtype)
    if target.dim() == 4:
        target = target.unsqueeze(1)
    return pred - target


def electron_profile_from_ipe(ipe: Tensor, alt_m: Tensor) -> Tensor:
    """Column-normalized electron-density vertical profile.

    Returns rho [B,1,T,Z,Y,X] satisfying sum_z rho = 1 approximately when
    weighted by altitude cell thickness.
    """
    ipe = _ensure_6d(ipe, "ipe")
    ne = ipe[:, 0:5].clamp_min(0.0).sum(dim=1, keepdim=True)
    dh = altitude_dh(alt_m, ne).to(device=ne.device, dtype=ne.dtype)
    mass = (ne * dh).sum(dim=3, keepdim=True).clamp_min(1.0)
    return ne * dh / mass


def _tec_map_to_column_electrons(target_tecu: Tensor, ref_ne: Tensor) -> Tensor:
    """Convert a TECU map to a column electron correction [B,1,T,1,Y,X]."""
    target = target_tecu.to(device=ref_ne.device, dtype=ref_ne.dtype)
    if target.dim() == 4:          # [B,T,Y,X]
        target = target[:, None, :, None, :, :]
    elif target.dim() == 5:        # [B,1,T,Y,X]
        target = target[:, :, :, None, :, :]
    elif target.dim() == 6:        # already broadcastable
        pass
    else:
        raise ValueError(f"TEC map must be [B,T,Y,X], [B,1,T,Y,X], or 6-D, got {target.shape}")
    return target * 1.0e16


def _ipe_electron_density(ipe: Tensor) -> Tensor:
    """Electron density from the five ion channels, [B,1,T,Z,Y,X]."""
    ipe = _ensure_6d(ipe, "ipe")
    return ipe[:, 0:5].clamp_min(0.0).sum(dim=1, keepdim=True)


def project_column_observable(delta_ne: Tensor, alt_m: Tensor, profile_ne: Tensor | None = None) -> Tensor:
    """Project a 3-D Ne correction onto the VTEC-observable column mode.

    If ``profile_ne`` is omitted, the observable mode is uniformly distributed
    in altitude under the finite-volume ``dh`` metric. If a prior profile is
    supplied, the observable correction preserves that vertical profile:
    P_parallel(delta)(z)=profile(z)/H(profile)*H(delta). In both cases,
    H(P_parallel(delta)) = H(delta).
    """
    delta_ne = _ensure_6d(delta_ne, "delta_ne")
    dh = altitude_dh(alt_m, delta_ne).to(device=delta_ne.device, dtype=delta_ne.dtype)
    col = (delta_ne * dh).sum(dim=3, keepdim=True)

    if profile_ne is None:
        total_h = dh.sum(dim=3, keepdim=True).clamp_min(1.0)
        return col / total_h

    profile = _ensure_6d(profile_ne.to(device=delta_ne.device, dtype=delta_ne.dtype), "profile_ne").clamp_min(0.0)
    denom = (profile * dh).sum(dim=3, keepdim=True).clamp_min(1.0)
    return profile * (col / denom)


def project_column_null(delta_ne: Tensor, alt_m: Tensor, profile_ne: Tensor | None = None) -> Tensor:
    """Remove the VTEC-observable component; result has near-zero TEC integral."""
    return delta_ne - project_column_observable(delta_ne, alt_m, profile_ne=profile_ne)


def profile_preserving_observable_correction(raw_ipe: Tensor, target_residual_tecu: Tensor, alt_m: Tensor) -> Tensor:
    """Analytic VTEC-observable correction using the decomposition-prior profile.

    ``raw_ipe`` supplies the GIM-decomposition prior. The correction satisfies
    H(DeltaNe_parallel)=DeltaTEC and preserves the prior Ne vertical shape.
    """
    raw_ipe = _ensure_6d(raw_ipe, "raw_ipe")
    ne0 = _ipe_electron_density(raw_ipe)
    dh = altitude_dh(alt_m.to(device=raw_ipe.device, dtype=raw_ipe.dtype), ne0)
    prior_col = (ne0 * dh).sum(dim=3, keepdim=True).clamp_min(1.0)
    target_col = _tec_map_to_column_electrons(target_residual_tecu, ne0)
    return ne0 * (target_col / prior_col)


def recompose_ipe_with_target_ne(pred_ipe: Tensor, target_ne: Tensor, density_floor: float = 1.0) -> Tensor:
    """Replace ion-density channels so their sum equals target_ne.

    The predicted ion composition fractions are preserved, while Ti, Te and ExB
    velocity channels are left unchanged.
    """
    pred_ipe = _ensure_6d(pred_ipe, "pred_ipe")
    target_ne = _ensure_6d(target_ne.to(device=pred_ipe.device, dtype=pred_ipe.dtype), "target_ne")
    ions = pred_ipe[:, 0:5].clamp_min(density_floor)
    frac = ions / ions.sum(dim=1, keepdim=True).clamp_min(5.0 * density_floor)
    out = pred_ipe.clone()
    out[:, 0:5] = frac * target_ne.clamp_min(density_floor)
    return out


def apply_gim_observable_null_decomposition(
    pred_phys: Mapping[str, Tensor],
    cond: Mapping[str, Tensor],
    cfg: PhysicsConfig,
) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
    """Apply explicit VTEC-observable/null-space recomposition to IPE Ne.

    The raw diffusion prediction provides a 3-D electron-density correction
    relative to the GIM-decomposition prior stored in ``cond["ipe_x0_raw"]``.
    Its VTEC-observable component is replaced by the analytic GIM column
    correction, while the residual vertical
    redistribution is projected onto the VTEC-null subspace:

        Ne_final = Ne_prior + DeltaNe_parallel(GIM)
                   + P_null(Ne_pred - Ne_prior).

    This function modifies the five ion-density channels of ``ipe``.
    """
    if "ipe_x0_raw" not in cond or "TEC_RESIDUAL" not in cond or "ipe_alt_m" not in cond:
        zero = torch.zeros((), device=pred_phys["ipe"].device, dtype=pred_phys["ipe"].dtype)
        return dict(pred_phys), {"gim/null_integral": zero, "gim/null_magnitude": zero}

    pred_ipe = pred_phys["ipe"]
    raw_ipe = cond["ipe_x0_raw"].to(device=pred_ipe.device, dtype=pred_ipe.dtype)
    alt_m = cond["ipe_alt_m"].to(device=pred_ipe.device, dtype=pred_ipe.dtype)

    ne0 = _ipe_electron_density(raw_ipe)
    ne_pred = _ipe_electron_density(pred_ipe)
    delta_raw = ne_pred - ne0

    delta_parallel = profile_preserving_observable_correction(raw_ipe, cond["TEC_RESIDUAL"], alt_m)
    delta_null = project_column_null(delta_raw, alt_m, profile_ne=ne0)
    ne_final = ne0 + delta_parallel + delta_null

    density_floor = getattr(cfg, "density_floor", 1.0)
    ipe_final = recompose_ipe_with_target_ne(pred_ipe, ne_final, density_floor=density_floor)
    pred_proj = dict(pred_phys)
    pred_proj["ipe"] = ipe_final

    null_tec = compute_tec_from_ne(delta_null, alt_m, target_unit="TECU")
    diag = {
        "gim/null_integral": F.smooth_l1_loss(null_tec, torch.zeros_like(null_tec)),
        "gim/null_magnitude": ((delta_null / 1.0e11).pow(2).mean() + 1.0e-12).sqrt(),
    }
    return pred_proj, diag


def time_derivative_5d(x: Tensor, time_hours: Tensor, eps: float = 1e-8) -> Tensor:
    """Finite time derivative for [B,C,T,Y,X] using physical seconds."""
    if x.dim() != 5:
        raise ValueError(f"x must be [B,C,T,Y,X], got {x.shape}")
    B, C, T, Y, X = x.shape
    if T <= 1:
        return torch.zeros_like(x)
    th = time_hours.to(device=x.device, dtype=x.dtype)
    if th.dim() == 1:
        th = th[None].repeat(B, 1)
    if th.dim() != 2 or th.shape[0] != B or th.shape[1] != T:
        raise ValueError(f"time_hours must be [T] or [B,T], got {time_hours.shape}; expected B={B}, T={T}")
    ts = th * 3600.0
    out = torch.zeros_like(x)
    # forward/backward boundaries
    dt0 = (ts[:, 1] - ts[:, 0]).abs().clamp_min(eps)[:, None, None, None]
    dte = (ts[:, -1] - ts[:, -2]).abs().clamp_min(eps)[:, None, None, None]
    out[:, :, 0] = (x[:, :, 1] - x[:, :, 0]) / dt0
    out[:, :, -1] = (x[:, :, -1] - x[:, :, -2]) / dte
    if T >= 3:
        dtc = (ts[:, 2:] - ts[:, :-2]).abs().clamp_min(eps)[:, None, :, None, None]
        out[:, :, 1:-1] = (x[:, :, 2:] - x[:, :, :-2]) / dtc
    return out


def gim_column_temporal_residual(ipe: Tensor, tec_gim: Tensor, alt_m: Tensor, time_hours: Tensor) -> Tensor:
    """Observation-space temporal residual: d TEC_pred/dt - d TEC_GIM/dt."""
    tec_pred = compute_tec_from_ipe(ipe, alt_m, target_unit="TECU")  # [B,1,T,Y,X]
    target = tec_gim.to(device=tec_pred.device, dtype=tec_pred.dtype)
    if target.dim() == 4:
        target = target.unsqueeze(1)
    return time_derivative_5d(tec_pred, time_hours) - time_derivative_5d(target, time_hours)


def profile_temporal_residual(ipe_pred: Tensor, ipe_prior: Tensor, alt_m: Tensor, time_hours: Tensor) -> Tensor:
    """GIM-null vertical redistribution temporal residual."""
    rho_pred = electron_profile_from_ipe(ipe_pred, alt_m)
    rho_prior = electron_profile_from_ipe(ipe_prior, alt_m).to(device=rho_pred.device, dtype=rho_pred.dtype)
    # rho is 6-D; apply derivative along time with the native time coordinate by reshaping Z into channels.
    B, C, T, Z, Y, X = rho_pred.shape
    pred5 = rho_pred.reshape(B, C * Z, T, Y, X)
    prior5 = rho_prior.reshape(B, C * Z, T, Y, X)
    res5 = time_derivative_5d(pred5, time_hours) - time_derivative_5d(prior5, time_hours)
    return res5.reshape(B, C, T, Z, Y, X)
