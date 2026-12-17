# -*- coding: utf-8 -*-
"""
Loss assembly for WAM-IPE conditional diffusion with GNSS-GIM and COSMIC-2.

The diffusion data loss uses normalized model space. The physics and
observation losses use physical space after the inverse transform.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import torch
import torch.nn.functional as F

from physics1 import (
    PhysicsConfig,
    collect_weak_physics_operators,
    compute_tec_from_ipe,
    compute_tec_delta_from_ipe_delta,
    column_residual_tecu,
    altitude_dh,
    electron_profile_from_ipe,
    apply_gim_observable_null_decomposition,
)
from physics_acceleration import prepare_physics_metrics, collect_target_operators

Tensor = torch.Tensor


@dataclass
class DiffusionSchedule:
    betas: Tensor
    alphas: Tensor
    alphas_cumprod: Tensor

    def to(self, device: torch.device) -> "DiffusionSchedule":
        return DiffusionSchedule(
            betas=self.betas.to(device),
            alphas=self.alphas.to(device),
            alphas_cumprod=self.alphas_cumprod.to(device),
        )


@dataclass
class StateScaler:
    """Deterministic transforms between physical values and diffusion/model space."""
    density_floor: float = 1.0
    temp_scale: float = 1000.0
    velocity_scale: float = 500.0
    log_density_min: float = 0.0
    log_density_max: float = 16.0

    def _log_density(self, x: Tensor) -> Tensor:
        return torch.log10(x.clamp_min(self.density_floor))

    def _exp_density(self, x: Tensor) -> Tensor:
        # Prevent inf/NaN from unconstrained diffusion outputs before physics losses.
        # log10 density is clipped to a broad physical/numerical range.
        x = x.clamp(min=self.log_density_min, max=self.log_density_max)
        return torch.pow(torch.tensor(10.0, device=x.device, dtype=x.dtype), x).clamp_min(self.density_floor)

    def to_model_space(self, x: Mapping[str, Tensor]) -> Dict[str, Tensor]:
        wam, ipe = x["wam"], x["ipe"]
        wam_out = torch.empty_like(wam)
        ipe_out = torch.empty_like(ipe)

        # WAM: Tn, O, O2, N2, u, v, w
        wam_out[:, 0:1] = wam[:, 0:1] / self.temp_scale
        for c in (1, 2, 3):
            wam_out[:, c:c + 1] = self._log_density(wam[:, c:c + 1])
        wam_out[:, 4:7] = wam[:, 4:7] / self.velocity_scale

        # IPE: five ion densities, Ti, Te, ExB velocities
        for c in range(5):
            ipe_out[:, c:c + 1] = self._log_density(ipe[:, c:c + 1])
        ipe_out[:, 5:7] = ipe[:, 5:7] / self.temp_scale
        ipe_out[:, 7:10] = ipe[:, 7:10] / self.velocity_scale
        return {"wam": wam_out, "ipe": ipe_out}

    def to_physical_space(self, x: Mapping[str, Tensor]) -> Dict[str, Tensor]:
        wam, ipe = x["wam"], x["ipe"]
        wam_out = torch.empty_like(wam)
        ipe_out = torch.empty_like(ipe)

        wam_out[:, 0:1] = wam[:, 0:1] * self.temp_scale
        for c in (1, 2, 3):
            wam_out[:, c:c + 1] = self._exp_density(wam[:, c:c + 1])
        wam_out[:, 4:7] = wam[:, 4:7] * self.velocity_scale

        for c in range(5):
            ipe_out[:, c:c + 1] = self._exp_density(ipe[:, c:c + 1])
        ipe_out[:, 5:7] = ipe[:, 5:7] * self.temp_scale
        ipe_out[:, 7:10] = ipe[:, 7:10] * self.velocity_scale
        return {"wam": wam_out, "ipe": ipe_out}


@dataclass
class LossConfig:
    # diffusion setup
    training_stage: str = "stage3"  # stage1, stage2, stage3
    prediction_type: str = "x0"     # x0, eps, v
    data_loss_type: str = "huber"
    residual_norm: str = "charbonnier"
    tec_loss_type: str = "l2"

    # global weights
    data_weight: float = 1.0
    # Weak regularizer: data loss remains the dominant objective.
    physics_weight: float = 1.0
    use_timestep_anneal: bool = True
    anneal_power: float = 1.0

    # 完整物理残差很耗时。
    # 这里控制只在低噪声扩散步计算完整 PDE 残差。
    use_physics_timestep_gate: bool = True

    # 如果为 None，则用 physics_timestep_fraction 自动计算 cutoff。
    # 如果设成整数，例如 150，则直接使用 t <= 150。
    physics_timestep_cutoff: Optional[int] = None

    # 当总扩散步数为 500，fraction=0.30 时，cutoff≈150。
    physics_timestep_fraction: float = 0.30

    # 如果 batch 里只有一部分样本满足 t <= cutoff，
    # 就只对这部分样本计算物理残差。
    physics_subset_batch: bool = True

    # 如果 batch 里只有一部分样本计算了物理残差，
    # 是否按激活比例缩放物理损失。
    physics_scale_by_active_fraction: bool = True

    # Observation and profile weights. The three instantaneous profile/peak
    # terms use matched COSMIC-2 profiles.
    tec_weight: float = 0.1
    column_residual_weight: float = 0.0
    profile_weight: float = 1.0
    peak_amplitude_weight: float = 1.0
    peak_height_weight: float = 1.0
    gim_temporal_weight: float = 1.0
    profile_temporal_weight: float = 1.0
    positivity_weight: float = 0.0
    # Extra supervision for IPE ion-density channels (0:5) in model/log space.
    # This prevents the 10-channel aggregate IPE data loss from hiding density errors.
    ipe_density_data_weight: float = 2.0

    # explicit VTEC-observable / VTEC-null decomposition
    use_explicit_gim_decomposition: bool = False
    # When the GIM-decomposition prior is the previous corrected frame, the
    # analytic column correction is an observation-assimilation step rather than
    # a dynamically generated state. Applying full continuity physics directly
    # to that assimilated state can create huge dNe/dt residuals. Therefore, by
    # default, full physics residuals are evaluated on the raw model prediction,
    # while GIM/operator losses are evaluated on the decomposed state.
    physics_on_decomposed_state: bool = False
    null_integral_weight: float = 0.0
    null_magnitude_weight: float = 0.0

    # residual-specific weights for the full WAM-IPE physics module
    weights: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = default_physics_weights(self.training_stage)


def default_physics_weights(stage: str = "stage3") -> Dict[str, float]:
    """Default weights for the six stage-3 physics operators."""
    if stage != "stage3":
        raise ValueError(f"This loss file keeps only stage3 physics, got stage={stage}")
    return {
        "neutral_hydrostatic": 1.0,
        "neutral_continuity": 1.0,
        "neutral_temperature": 1.0,
        "ipe_exb_transport": 1.0,
        "ipe_momentum": 1.0,
        "ipe_temperature": 1.0,
    }


def make_stage1_loss_config(prediction_type: str = "x0") -> LossConfig:
    raise RuntimeError("This replacement keeps only stage3. Use make_stage3_loss_config().")


def make_stage2_loss_config(prediction_type: str = "x0") -> LossConfig:
    raise RuntimeError("This replacement keeps only stage3. Use make_stage3_loss_config().")


def make_stage3_loss_config(prediction_type: str = "x0") -> LossConfig:
    return LossConfig(training_stage="stage3", prediction_type=prediction_type)


# -----------------------------------------------------------------------------
# Diffusion helpers
# -----------------------------------------------------------------------------

def build_linear_schedule(num_steps: int, beta_start: float, beta_end: float) -> DiffusionSchedule:
    betas = torch.linspace(beta_start, beta_end, num_steps)
    alphas = 1.0 - betas
    return DiffusionSchedule(betas=betas, alphas=alphas, alphas_cumprod=torch.cumprod(alphas, dim=0))


def _extract(a: Tensor, t: Tensor, x: Tensor) -> Tensor:
    out = a.to(x.device).gather(0, t.to(x.device))
    return out.reshape(t.shape[0], *([1] * (x.dim() - 1))).to(device=x.device, dtype=x.dtype)


def q_sample_branch(x0: Tensor, t: Tensor, schedule: DiffusionSchedule, noise: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
    if noise is None:
        noise = torch.randn_like(x0)
    sqrt_ab = torch.sqrt(_extract(schedule.alphas_cumprod, t, x0)).clamp_min(1e-8)
    sqrt_om = torch.sqrt(1.0 - _extract(schedule.alphas_cumprod, t, x0)).clamp_min(1e-8)
    return sqrt_ab * x0 + sqrt_om * noise, noise


def q_sample_dict(x0: Mapping[str, Tensor], t: Tensor, schedule: DiffusionSchedule) -> tuple[Dict[str, Tensor], Dict[str, Tensor]]:
    wam, nw = q_sample_branch(x0["wam"], t, schedule)
    ipe, ni = q_sample_branch(x0["ipe"], t, schedule)
    return {"wam": wam, "ipe": ipe}, {"wam": nw, "ipe": ni}


def predict_x0_from_eps(model_output: Tensor, x_t: Tensor, t: Tensor, schedule: DiffusionSchedule) -> Tensor:
    sqrt_ab = torch.sqrt(_extract(schedule.alphas_cumprod, t, x_t)).clamp_min(1e-8)
    sqrt_one_minus = torch.sqrt(1.0 - _extract(schedule.alphas_cumprod, t, x_t)).clamp_min(1e-8)
    return (x_t - sqrt_one_minus * model_output) / sqrt_ab


def predict_x0_from_v(model_output: Tensor, x_t: Tensor, t: Tensor, schedule: DiffusionSchedule) -> Tensor:
    sqrt_ab = torch.sqrt(_extract(schedule.alphas_cumprod, t, x_t)).clamp_min(1e-8)
    sqrt_one_minus = torch.sqrt(1.0 - _extract(schedule.alphas_cumprod, t, x_t)).clamp_min(1e-8)
    return sqrt_ab * x_t - sqrt_one_minus * model_output


def infer_x0_branch(model_output: Tensor, x_t: Tensor, t: Tensor, schedule: DiffusionSchedule, prediction_type: str) -> Tensor:
    if prediction_type == "x0":
        return model_output
    if prediction_type == "eps":
        return predict_x0_from_eps(model_output, x_t, t, schedule)
    if prediction_type == "v":
        return predict_x0_from_v(model_output, x_t, t, schedule)
    raise ValueError(prediction_type)


def infer_x0_dict(model_output: Mapping[str, Tensor], x_t: Mapping[str, Tensor], t: Tensor, schedule: DiffusionSchedule, prediction_type: str) -> Dict[str, Tensor]:
    return {
        "wam": infer_x0_branch(model_output["wam"], x_t["wam"], t, schedule, prediction_type),
        "ipe": infer_x0_branch(model_output["ipe"], x_t["ipe"], t, schedule, prediction_type),
    }


# -----------------------------------------------------------------------------
# Loss helpers
# -----------------------------------------------------------------------------

def reduce_residual(x: Tensor, norm: str, eps: float = 1e-8) -> Tensor:
    if norm == "l1":
        return x.abs().mean()
    if norm == "l2":
        return (x ** 2).mean()
    if norm == "charbonnier":
        return torch.sqrt(x ** 2 + eps ** 2).mean()
    raise ValueError(norm)


def data_fidelity_loss(pred: Tensor, target: Tensor, loss_type: str) -> Tensor:
    if loss_type == "l1":
        return F.l1_loss(pred, target)
    if loss_type == "l2":
        return F.mse_loss(pred, target)
    if loss_type == "huber":
        return F.smooth_l1_loss(pred, target)
    raise ValueError(loss_type)


def physics_anneal_factor(t: Optional[Tensor], schedule: Optional[DiffusionSchedule], power: float) -> Tensor:
    if t is None or schedule is None:
        return torch.tensor(1.0)
    ab = schedule.alphas_cumprod.to(t.device).gather(0, t)
    return ab.clamp(0.05, 1.0).pow(power).mean()

def physics_timestep_gate(
    t: Tensor,
    schedule: DiffusionSchedule,
    loss_cfg: LossConfig,
) -> tuple[Tensor, int]:
    """Select samples on which the weak physics regularizer is evaluated."""
    total_steps = int(schedule.alphas_cumprod.numel())

    if not loss_cfg.use_physics_timestep_gate:
        return torch.ones_like(t, dtype=torch.bool), total_steps - 1

    if loss_cfg.physics_timestep_cutoff is None:
        frac = float(loss_cfg.physics_timestep_fraction)
        frac = max(0.0, min(1.0, frac))
        cutoff = int(round((total_steps - 1) * frac))
    else:
        cutoff = int(loss_cfg.physics_timestep_cutoff)

    cutoff = max(0, min(total_steps - 1, cutoff))
    return t <= cutoff, cutoff


def _slice_batch_mapping(
    mapping: Mapping[str, Tensor],
    mask: Tensor,
    batch_size: int,
) -> Dict[str, Tensor]:
    """
    只裁剪带 batch 维度的张量。

    例如：
        pred_phys["wam"] 是 [B,C,T,Z,Y,X]，需要裁剪。
        cond["lat_deg"] 可能是 [B,Y] 或 [Y]，前者裁剪，后者不裁剪。
    """
    out: Dict[str, Tensor] = {}

    for k, v in mapping.items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == batch_size:
            out[k] = v[mask.to(device=v.device)]
        else:
            out[k] = v

    return out


def _scale_scalar_terms(terms: Dict[str, Tensor], scale: Tensor) -> Dict[str, Tensor]:
    """
    对标量损失项做缩放。

    诊断量比如 physics/anneal 不缩放。
    """
    if scale.ndim != 0:
        scale = scale.mean()

    out: Dict[str, Tensor] = {}

    for k, v in terms.items():
        if torch.is_tensor(v) and v.ndim == 0 and not k.endswith("/anneal"):
            out[k] = v * scale.to(device=v.device, dtype=v.dtype)
        else:
            out[k] = v

    return out


def compute_full_physics_losses(
    pred_phys: Mapping[str, Tensor],
    target_phys: Mapping[str, Tensor],
    cond: Mapping[str, Tensor],
    phys_cfg: PhysicsConfig,
    loss_cfg: LossConfig,
    t: Optional[Tensor] = None,
    schedule: Optional[DiffusionSchedule] = None,
) -> Dict[str, Tensor]:
    """Match predicted weak-physics operators to detached WAM-IPE target values."""
    metrics = prepare_physics_metrics(pred_phys, cond, phys_cfg)
    pred_ops = collect_weak_physics_operators(pred_phys, cond, phys_cfg, metrics=metrics)
    with torch.no_grad():
        target_ops = collect_target_operators(
            target_phys, cond, phys_cfg, metrics=metrics,
            cache_tag=cond.get("_physics_scaler_tag", ()),
        )

    losses: Dict[str, Tensor] = {}
    total = torch.zeros((), device=pred_phys["wam"].device, dtype=pred_phys["wam"].dtype)

    for name, pred_op in pred_ops.items():
        w = float(loss_cfg.weights.get(name, 0.0))
        if w == 0.0:
            continue
        target_op = target_ops[name].to(device=pred_op.device, dtype=pred_op.dtype)
        residual = pred_op - target_op
        val = reduce_residual(residual, loss_cfg.residual_norm, phys_cfg.eps)
        losses[f"physics/{name}"] = val
        total = total + w * val

    anneal = physics_anneal_factor(t, schedule, loss_cfg.anneal_power).to(total.device)
    if not loss_cfg.use_timestep_anneal:
        anneal = torch.ones_like(total)
    losses["physics/anneal"] = anneal.detach()
    losses["physics/full_total"] = loss_cfg.physics_weight * anneal * total
    return losses


def _loss_from_residual(res: Tensor, loss_type: str) -> Tensor:
    if loss_type == "l1":
        return res.abs().mean()
    if loss_type == "l2":
        return (res ** 2).mean()
    if loss_type == "huber":
        return F.smooth_l1_loss(res, torch.zeros_like(res))

    raise ValueError(loss_type)


def tec_observation_loss(pred_phys: Mapping[str, Tensor], cond: Mapping[str, Tensor], loss_type: str) -> Tensor:
    if "TEC_GIM" not in cond:
        return torch.zeros((), device=pred_phys["ipe"].device, dtype=pred_phys["ipe"].dtype)
    res = column_residual_tecu(pred_phys["ipe"], cond["TEC_GIM"], cond["ipe_alt_m"])
    return _loss_from_residual(res, loss_type)


def column_residual_loss(pred_phys: Mapping[str, Tensor], cond: Mapping[str, Tensor], loss_type: str) -> Tensor:
    if "ipe_x0_raw" not in cond or "TEC_RESIDUAL" not in cond:
        return torch.zeros((), device=pred_phys["ipe"].device, dtype=pred_phys["ipe"].dtype)
    pred_delta = pred_phys["ipe"] - cond["ipe_x0_raw"].to(device=pred_phys["ipe"].device, dtype=pred_phys["ipe"].dtype)
    # Delta fields can be positive or negative, so do not clamp ion-density channels here.
    tec_delta = compute_tec_delta_from_ipe_delta(pred_delta, cond["ipe_alt_m"], target_unit="TECU")
    target = cond["TEC_RESIDUAL"].to(device=tec_delta.device, dtype=tec_delta.dtype)
    if target.dim() == 4:
        target = target.unsqueeze(1)
    return _loss_from_residual(tec_delta - target, loss_type)


def _sample_ionprf_profiles(ipe: Tensor, cond: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor] | None:
    """Sample generated Ne at each observed tangent point on the IPE heights."""
    frames = cond.get("ionprf_frame_index")
    if frames is None or frames.numel() == 0:
        return None
    frames = frames.to(device=ipe.device)
    batch, profile = torch.where(frames >= 0)
    if batch.numel() == 0:
        return None

    rows = cond["ionprf_profiles"].to(ipe)[batch, profile]
    y, x, observed = rows.unbind(dim=-1)
    frame = frames[batch, profile][:, None]
    level = torch.arange(ipe.shape[3], device=ipe.device)[None, :]
    y0, x0 = y.long(), x.long()
    y1 = (y0 + 1).clamp_max(ipe.shape[4] - 1)
    x1 = (x0 + 1).clamp_max(ipe.shape[5] - 1)

    def electron_density(iy: Tensor, ix: Tensor) -> Tensor:
        return ipe[batch[:, None], :5, frame, level, iy, ix].sum(dim=-1)

    lower = torch.lerp(electron_density(y0, x0), electron_density(y0, x1), x - x0)
    upper = torch.lerp(electron_density(y1, x0), electron_density(y1, x1), x - x0)
    predicted = torch.lerp(lower, upper, y - y0).masked_fill(observed <= 0.0, 0.0)
    altitude = cond["ipe_alt_m"].to(ipe)
    altitude = altitude[batch] if altitude.dim() == 2 else altitude.expand_as(observed)
    return predicted, observed, altitude


def vertical_profile_loss(pred_ne: Tensor, obs_ne: Tensor, alt_m: Tensor) -> Tensor:
    """Match column-normalized electron content over the common height support."""
    dh = altitude_dh(alt_m)
    pred_mass, obs_mass = pred_ne * dh, obs_ne * dh
    pred_rho = pred_mass / pred_mass.sum(dim=1, keepdim=True).clamp_min(1.0)
    obs_rho = obs_mass / obs_mass.sum(dim=1, keepdim=True).clamp_min(1.0)
    residual = F.smooth_l1_loss(pred_rho, obs_rho, reduction="none")
    return (residual.sum(dim=1) / (obs_ne > 0.0).sum(dim=1)).mean()


def peak_amplitude_loss(pred_ne: Tensor, obs_ne: Tensor) -> Tensor:
    """Match logarithmic NmF2 on the common height support."""
    pred_nmf2 = pred_ne.amax(dim=1).clamp_min(1.0)
    obs_nmf2 = obs_ne.amax(dim=1).clamp_min(1.0)
    return F.smooth_l1_loss(pred_nmf2.log10(), obs_nmf2.log10())


def peak_height_loss(pred_ne: Tensor, obs_ne: Tensor, alt_m: Tensor, tau: float = 0.05) -> Tensor:
    """Match soft HmF2 in units of 100 km using dimensionless density logits."""
    valid = obs_ne > 0.0
    alt_norm = alt_m / 1.0e5

    def soft_height(ne: Tensor) -> Tensor:
        relative_ne = ne / ne.amax(dim=1, keepdim=True).clamp_min(1.0)
        weights = (relative_ne / tau).masked_fill(~valid, -torch.inf).softmax(dim=1)
        return (weights * alt_norm).sum(dim=1)

    return F.smooth_l1_loss(soft_height(pred_ne), soft_height(obs_ne))


def positivity_loss(pred_phys: Mapping[str, Tensor]) -> Tensor:
    wam, ipe = pred_phys["wam"], pred_phys["ipe"]
    parts = [F.relu(-wam[:, 0:4]).mean(), F.relu(-ipe[:, 0:7]).mean()]
    return sum(parts)


def gim_temporal_loss(pred_phys: Mapping[str, Tensor], cond: Mapping[str, Tensor]) -> Tensor:
    if "TEC_GIM" not in cond or "time_hours" not in cond:
        return torch.zeros((), device=pred_phys["ipe"].device, dtype=pred_phys["ipe"].dtype)
    tec_pred = compute_tec_from_ipe(
        pred_phys["ipe"],
        cond["ipe_alt_m"],
        target_unit="TECU",
    )  # [B,1,T,Y,X]
    target = cond["TEC_GIM"].to(device=tec_pred.device, dtype=tec_pred.dtype)
    if target.dim() == 4:
        target = target.unsqueeze(1)
    if tec_pred.shape[2] <= 1 or target.shape[2] <= 1:
        return torch.zeros((), device=tec_pred.device, dtype=tec_pred.dtype)
    d_pred = tec_pred[:, :, 1:] - tec_pred[:, :, :-1]
    d_target = target[:, :, 1:] - target[:, :, :-1]
    return reduce_residual(d_pred - d_target, "charbonnier", 1e-8)


def profile_temporal_loss(pred_phys: Mapping[str, Tensor], cond: Mapping[str, Tensor]) -> Tensor:
    if "ipe_x0_raw" not in cond or "time_hours" not in cond:
        return torch.zeros((), device=pred_phys["ipe"].device, dtype=pred_phys["ipe"].dtype)
    rho_pred = electron_profile_from_ipe(pred_phys["ipe"], cond["ipe_alt_m"])
    rho_target = electron_profile_from_ipe(
        cond["ipe_x0_raw"].to(device=pred_phys["ipe"].device, dtype=pred_phys["ipe"].dtype),
        cond["ipe_alt_m"],
    )
    if rho_pred.shape[2] <= 1 or rho_target.shape[2] <= 1:
        return torch.zeros((), device=rho_pred.device, dtype=rho_pred.dtype)
    d_pred = rho_pred[:, :, 1:] - rho_pred[:, :, :-1]
    d_target = rho_target[:, :, 1:] - rho_target[:, :, :-1]
    return reduce_residual(d_pred - d_target, "charbonnier", 1e-8)


def compute_total_loss(
    model_output: Mapping[str, Tensor],
    target_x0_model: Mapping[str, Tensor],
    cond: Mapping[str, Tensor],
    phys_cfg: PhysicsConfig,
    loss_cfg: LossConfig,
    scaler: StateScaler,
    x_t: Mapping[str, Tensor],
    t: Tensor,
    schedule: DiffusionSchedule,
    debug: bool = False,
    pred_x0_model: Mapping[str, Tensor] | None = None,
    pred_phys_raw: Mapping[str, Tensor] | None = None,
    target_phys_raw: Mapping[str, Tensor] | None = None,
) -> Dict[str, Tensor]:
    """Assemble the stage-3 total loss."""
    if loss_cfg.training_stage != "stage3":
        raise ValueError(f"This replacement keeps only stage3, got {loss_cfg.training_stage}")

    def log(msg: str) -> None:
        if debug:
            print(f"[compute_total_loss] {msg}", flush=True)

    if pred_x0_model is None:
        pred_x0_model = infer_x0_dict(model_output, x_t, t, schedule, loss_cfg.prediction_type)
    cond = dict(cond)
    cond["_physics_scaler_tag"] = tuple(vars(scaler).items())

    log("data losses")
    data_wam = data_fidelity_loss(pred_x0_model["wam"], target_x0_model["wam"], loss_cfg.data_loss_type)
    data_ipe = data_fidelity_loss(pred_x0_model["ipe"], target_x0_model["ipe"], loss_cfg.data_loss_type)

    # IPE channel-wise diagnostics and optional extra density supervision.
    # IPE 0:5 are ion density channels in model/log space and are the only
    # channels that directly determine TEC. The aggregate 10-channel IPE loss
    # can decrease even when density channels remain wrong.
    data_ipe_density = data_fidelity_loss(
        pred_x0_model["ipe"][:, 0:5],
        target_x0_model["ipe"][:, 0:5],
        loss_cfg.data_loss_type,
    )
    data_ipe_temp = data_fidelity_loss(
        pred_x0_model["ipe"][:, 5:7],
        target_x0_model["ipe"][:, 5:7],
        loss_cfg.data_loss_type,
    )
    data_ipe_velocity = data_fidelity_loss(
        pred_x0_model["ipe"][:, 7:10],
        target_x0_model["ipe"][:, 7:10],
        loss_cfg.data_loss_type,
    )
    data_base = data_wam + data_ipe
    data_density_extra = loss_cfg.ipe_density_data_weight * data_ipe_density

    log("inverse scaling")
    if pred_phys_raw is None:
        pred_phys_raw = scaler.to_physical_space(pred_x0_model)
    if target_phys_raw is None:
        target_phys_raw = scaler.to_physical_space(target_x0_model)

    # Explicit GIM decomposition is used to build the observation-consistent
    # state for GIM/operator losses.  Do not necessarily use this assimilated
    # state for full PDE residuals: with a previous-frame decomposition prior,
    # the analytic column correction can introduce large observation-driven
    # jumps that are not produced by the dynamics and will dominate dNe/dt.
    if loss_cfg.use_explicit_gim_decomposition:
        log("GIM observable/null decomposition")
        pred_phys_gim, decomp_regs = apply_gim_observable_null_decomposition(pred_phys_raw, cond, phys_cfg)
    else:
        pred_phys_gim, decomp_regs = pred_phys_raw, {}

    pred_phys_physics = pred_phys_gim if loss_cfg.physics_on_decomposed_state else pred_phys_raw

    zero = pred_x0_model["ipe"].new_zeros(())
    out: Dict[str, Tensor] = {
        "data/wam": data_wam,
        "data/ipe": data_ipe,
        "data/base": data_base,
        "data/ipe_density": data_ipe_density,
        "data/ipe_temp": data_ipe_temp,
        "data/ipe_velocity": data_ipe_velocity,
        "data/ipe_density_extra": data_density_extra,
        "data": data_base + data_density_extra,
    }

    # Model-space density diagnostics. Detach to keep these as pure logs.
    with torch.no_grad():
        q_pred = pred_x0_model["ipe"][:, 0:5]
        q_true = target_x0_model["ipe"][:, 0:5]
        out["diag/pred_q_mean"] = q_pred.mean().detach()
        out["diag/pred_q_std"] = q_pred.std(unbiased=False).detach()
        out["diag/pred_q_min"] = q_pred.min().detach()
        out["diag/pred_q_max"] = q_pred.max().detach()
        out["diag/target_q_mean"] = q_true.mean().detach()
        out["diag/target_q_std"] = q_true.std(unbiased=False).detach()
        out["diag/target_q_min"] = q_true.min().detach()
        out["diag/target_q_max"] = q_true.max().detach()
        out["diag/pred_q_below0_frac"] = (q_pred < 0).float().mean().detach()

    out.update(decomp_regs)

    # Weak-physics operator consistency.
    physics_mask, physics_cutoff = physics_timestep_gate(t, schedule, loss_cfg)
    physics_active_fraction = physics_mask.float().mean()

    out["physics/timestep_cutoff"] = torch.as_tensor(
        float(physics_cutoff),
        device=zero.device,
        dtype=zero.dtype,
    ).detach()

    out["physics/timestep_active_fraction"] = physics_active_fraction.detach()

    if loss_cfg.physics_weight > 0.0 and any(w > 0.0 for w in loss_cfg.weights.values()):

        if bool(physics_mask.any().item()):
            log("weak physics operator consistency on active low-noise timesteps")

            # 如果 batch 里只有部分样本满足 t <= cutoff，
            # 就只对这些样本计算完整物理残差。
            if (
                    loss_cfg.physics_subset_batch
                    and physics_mask.numel() == t.shape[0]
                    and not bool(physics_mask.all().item())
            ):
                batch_size = int(t.shape[0])

                pred_phys_for_residual = _slice_batch_mapping(
                    pred_phys_physics,
                    physics_mask,
                    batch_size,
                )
                target_phys_for_residual = _slice_batch_mapping(
                    target_phys_raw,
                    physics_mask,
                    batch_size,
                )

                cond_for_residual = _slice_batch_mapping(
                    cond,
                    physics_mask,
                    batch_size,
                )

                t_for_residual = t[physics_mask]

            else:
                pred_phys_for_residual = pred_phys_physics
                target_phys_for_residual = target_phys_raw
                cond_for_residual = cond
                t_for_residual = t

            phys_out = compute_full_physics_losses(
                pred_phys_for_residual,
                target_phys_for_residual,
                cond_for_residual,
                phys_cfg,
                loss_cfg,
                t=t_for_residual,
                schedule=schedule,
            )

            # 如果只对 batch 中一部分样本计算了物理残差，
            # 可以按比例缩放，避免物理项权重突然过大。
            if loss_cfg.physics_scale_by_active_fraction:
                phys_out = _scale_scalar_terms(
                    phys_out,
                    physics_active_fraction,
                )

            out.update(phys_out)

        else:
            log("skip weak physics losses at high-noise timesteps")
            out["physics/anneal"] = zero.detach()
            out["physics/full_total"] = zero

    else:
        out["physics/anneal"] = zero.detach()
        out["physics/full_total"] = zero

    # GNSS-GIM observation/operator constraints.
    # TEC is evaluated like the full physics residuals: only on low-noise
    # timesteps selected by physics_timestep_gate(). High-noise samples do not
    # enter the TEC integral and do not backpropagate TEC gradients.
    tec_mask = physics_mask
    tec_active_fraction = tec_mask.float().mean()
    out["gim/tec_active_fraction"] = tec_active_fraction.detach()

    pred_phys_for_tec = None
    cond_for_tec = None
    target_phys_for_tec = None
    tec_anneal = zero

    if loss_cfg.tec_weight > 0.0 and bool(tec_mask.any().item()):
        batch_size = int(t.shape[0])
        if (
            loss_cfg.physics_subset_batch
            and tec_mask.numel() == t.shape[0]
            and not bool(tec_mask.all().item())
        ):
            pred_phys_for_tec = _slice_batch_mapping(pred_phys_raw, tec_mask, batch_size)
            target_phys_for_tec = _slice_batch_mapping(target_phys_raw, tec_mask, batch_size)
            cond_for_tec = _slice_batch_mapping(cond, tec_mask, batch_size)
            t_for_tec = t[tec_mask]
        else:
            pred_phys_for_tec = pred_phys_raw
            target_phys_for_tec = target_phys_raw
            cond_for_tec = cond
            t_for_tec = t

        tec_anneal = physics_anneal_factor(
            t_for_tec,
            schedule,
            loss_cfg.anneal_power,
        ).to(device=zero.device, dtype=zero.dtype)
        if not loss_cfg.use_timestep_anneal:
            tec_anneal = torch.ones_like(zero)

        log("GIM TEC loss on active low-noise timesteps")
        out["gim/tec"] = tec_observation_loss(
            pred_phys_for_tec,
            cond_for_tec,
            loss_cfg.tec_loss_type,
        )
    else:
        out["gim/tec"] = zero

    out["gim/tec_anneal"] = tec_anneal.detach()
    out["gim/tec_effective"] = (
        tec_active_fraction.to(device=zero.device, dtype=zero.dtype)
        * tec_anneal
        * out["gim/tec"]
    )

    # Column residual is algebraically equivalent to the TEC residual when the
    # same prior/operator are used. Keep it disabled by default to avoid
    # duplicating TEC supervision.
    if loss_cfg.column_residual_weight > 0.0 and pred_phys_for_tec is not None:
        log("GIM column residual loss")
        out["gim/column_residual"] = column_residual_loss(
            pred_phys_for_tec,
            cond_for_tec,
            loss_cfg.tec_loss_type,
        )
    else:
        out["gim/column_residual"] = zero

    # Evaluate instantaneous F2 profile/peak losses on raw predictions at matched occultations.
    out["gim/profile"] = zero
    out["physics/peak_amplitude_extra"] = zero
    out["physics/peak_height_extra"] = zero
    out["diag/ionprf_profiles"] = zero
    if max(loss_cfg.profile_weight, loss_cfg.peak_amplitude_weight, loss_cfg.peak_height_weight) > 0.0:
        matched = _sample_ionprf_profiles(pred_phys_raw["ipe"], cond)
        if matched is not None:
            log("COSMIC-2 ionPrf profile and peak losses")
            pred_ne, obs_ne, obs_alt = matched
            out["diag/ionprf_profiles"] = zero.new_tensor(obs_ne.shape[0])
            if loss_cfg.profile_weight > 0.0:
                out["gim/profile"] = vertical_profile_loss(pred_ne, obs_ne, obs_alt)
            if loss_cfg.peak_amplitude_weight > 0.0:
                out["physics/peak_amplitude_extra"] = peak_amplitude_loss(pred_ne, obs_ne)
            if loss_cfg.peak_height_weight > 0.0:
                out["physics/peak_height_extra"] = peak_height_loss(pred_ne, obs_ne, obs_alt)

    if loss_cfg.gim_temporal_weight > 0.0:
        log("GIM temporal loss")
        out["gim/column_temporal"] = gim_temporal_loss(pred_phys_raw, cond)
    else:
        out["gim/column_temporal"] = zero

    if loss_cfg.profile_temporal_weight > 0.0:
        log("profile temporal loss")
        out["gim/profile_temporal"] = profile_temporal_loss(pred_phys_raw, cond)
    else:
        out["gim/profile_temporal"] = zero

    if loss_cfg.positivity_weight > 0.0:
        log("extra positivity loss")
        out["physics/positivity_extra"] = positivity_loss(pred_phys_raw)
    else:
        out["physics/positivity_extra"] = zero

    # Physical-space/TEC diagnostics. These are detached and only intended for
    # identifying whether TEC disagreement comes from prediction, target, or GIM.
    with torch.no_grad():
        # Diagnostics must follow the physics mask directly, not the TEC-loss
        # branch.  This keeps pred_Ne_z meaningful even when tec_weight == 0.
        if bool(physics_mask.any().item()):
            batch_size = int(t.shape[0])
            if (
                loss_cfg.physics_subset_batch
                and physics_mask.numel() == t.shape[0]
                and not bool(physics_mask.all().item())
            ):
                diag_pred_phys = _slice_batch_mapping(pred_phys_raw, physics_mask, batch_size)
                diag_target_phys = _slice_batch_mapping(target_phys_raw, physics_mask, batch_size)
                diag_cond = _slice_batch_mapping(cond, physics_mask, batch_size)
            else:
                diag_pred_phys = pred_phys_raw
                diag_target_phys = target_phys_raw
                diag_cond = cond
        else:
            # Rare batch with no t <= cutoff sample: keep diagnostics finite,
            # but mark active fraction = 0 in the existing log field.
            diag_pred_phys = pred_phys_raw
            diag_target_phys = target_phys_raw
            diag_cond = cond

        out["diag/pred_phys_ipe_density_mean"] = diag_pred_phys["ipe"][:, 0:5].mean().detach()
        out["diag/target_phys_ipe_density_mean"] = diag_target_phys["ipe"][:, 0:5].mean().detach()

        # 五种离子之和，近似电子密度 Ne
        # 输入形状：[B, 10, T, Z, Y, X]
        # 输出形状：[B, T, Z, Y, X]
        pred_ne = diag_pred_phys["ipe"][:, 0:5].sum(dim=1)
        target_ne = diag_target_phys["ipe"][:, 0:5].sum(dim=1)

        # 全体素线性电子密度均值
        out["diag/pred_ne_mean"] = pred_ne.mean().detach()
        out["diag/target_ne_mean"] = target_ne.mean().detach()
        out["diag/ne_mean_ratio"] = (
                pred_ne.mean() / target_ne.mean().clamp_min(1.0)
        ).detach()

        # 每个经纬度柱的最大电子密度，然后对 batch/time/水平位置平均
        # 高度维是 dim=2
        pred_nmf2 = pred_ne.amax(dim=2)
        target_nmf2 = target_ne.amax(dim=2)

        out["diag/pred_nmf2_mean"] = pred_nmf2.mean().detach()
        out["diag/target_nmf2_mean"] = target_nmf2.mean().detach()
        out["diag/nmf2_ratio"] = (
                pred_nmf2.mean() / target_nmf2.mean().clamp_min(1.0)
        ).detach()

        # 对 B、T、Y、X 求平均，保留高度维 Z
        pred_profile_z = pred_ne.mean(dim=(0, 1, 3, 4))
        target_profile_z = target_ne.mean(dim=(0, 1, 3, 4))

        out["diag/pred_profile_z"] = pred_profile_z.detach()
        out["diag/target_profile_z"] = target_profile_z.detach()
        out["diag/profile_ratio_z"] = (
                pred_profile_z / target_profile_z.clamp_min(1.0)
        ).detach()

        # 用一个标量概括各高度层相对幅值误差
        out["diag/profile_relative_mae"] = (
                (pred_profile_z - target_profile_z).abs()
                / target_profile_z.clamp_min(1.0)
        ).mean().detach()

        if "TEC_GIM" in diag_cond:
            pred_tec = compute_tec_from_ipe(
                diag_pred_phys["ipe"],
                diag_cond["ipe_alt_m"],
                target_unit="TECU",
            )
            target_tec = compute_tec_from_ipe(
                diag_target_phys["ipe"],
                diag_cond["ipe_alt_m"],
                target_unit="TECU",
            )
            gim = diag_cond["TEC_GIM"].to(device=pred_tec.device, dtype=pred_tec.dtype)
            if gim.dim() == 4:
                gim = gim.unsqueeze(1)
            out["diag/pred_tec_mean"] = pred_tec.mean().detach()
            out["diag/target_tec_mean"] = target_tec.mean().detach()
            out["diag/gim_tec_mean"] = gim.mean().detach()
            out["diag/pred_gim_mae"] = (pred_tec - gim).abs().mean().detach()
            out["diag/target_gim_mae"] = (target_tec - gim).abs().mean().detach()

    total = loss_cfg.data_weight * out["data"]
    total = total + out["physics/full_total"]
    total = total + loss_cfg.tec_weight * out["gim/tec_effective"]
    total = total + loss_cfg.column_residual_weight * out["gim/tec_effective"] * 0.0
    total = total + loss_cfg.profile_weight * out["gim/profile"]
    total = total + loss_cfg.peak_amplitude_weight * out["physics/peak_amplitude_extra"]
    total = total + loss_cfg.peak_height_weight * out["physics/peak_height_extra"]
    total = total + loss_cfg.gim_temporal_weight * out["gim/column_temporal"]
    total = total + loss_cfg.profile_temporal_weight * out["gim/profile_temporal"]
    total = total + loss_cfg.positivity_weight * out["physics/positivity_extra"]
    total = total + loss_cfg.null_integral_weight * out.get("gim/null_integral", zero)
    total = total + loss_cfg.null_magnitude_weight * out.get("gim/null_magnitude", zero)

    if not torch.isfinite(total).all():
        bad = []
        for k, v in out.items():
            if torch.is_tensor(v) and not torch.isfinite(v).all():
                bad.append(k)
        raise RuntimeError("Non-finite total loss. Bad terms: " + ", ".join(bad))

    out["total"] = total
    log("finished")
    return out


def pretty_loss_report(loss_dict: Mapping[str, Tensor], max_items: int = 30) -> str:
    preferred = [
        "total", "data", "data/base", "data/ipe_density", "data/ipe_density_extra",
        "physics/full_total",
        "gim/tec", "gim/tec_effective", "gim/tec_anneal", "gim/tec_active_fraction",
        "gim/column_residual", "gim/profile", "gim/column_temporal", "gim/profile_temporal",
        "physics/peak_amplitude_extra",
        "physics/peak_height_extra", "diag/ionprf_profiles",
        "diag/pred_q_mean", "diag/target_q_mean", "diag/pred_q_below0_frac",
        "diag/pred_tec_mean", "diag/target_tec_mean", "diag/pred_ne_mean", "diag/target_ne_mean", "diag/ne_mean_ratio",
        "diag/pred_nmf2_mean", "diag/target_nmf2_mean", "diag/nmf2_ratio", "diag/profile_relative_mae", "diag/gim_tec_mean",
        "diag/pred_gim_mae", "diag/target_gim_mae",
        "physics/neutral_hydrostatic", "physics/neutral_continuity", "physics/neutral_temperature",
        "physics/ipe_exb_transport", "physics/ipe_momentum", "physics/ipe_temperature",
    ]
    parts = []
    for k in preferred:
        v = loss_dict.get(k)
        if torch.is_tensor(v) and v.ndim == 0:
            parts.append(f"{k}={float(v.detach().cpu()):.4g}")
    for k, v in loss_dict.items():
        if len(parts) >= max_items:
            break
        if k in preferred:
            continue
        if torch.is_tensor(v) and v.ndim == 0:
            parts.append(f"{k}={float(v.detach().cpu()):.4g}")
    return " | ".join(parts)
