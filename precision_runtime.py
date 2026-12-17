"""Fixed per-run precision modes; physical state and master weights stay FP32."""
from dataclasses import dataclass
import os

import torch


_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
_BACKEND_API = None


def precision_name(value=None):
    if value is None:
        value = os.environ.get("TEC_PRECISION", "bf16")
    for name, dtype in _DTYPES.items():
        if value == dtype:
            return name
    name = str(value).strip().lower()
    name = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}.get(name, name)
    if name not in _DTYPES:
        raise ValueError(f"Unknown precision {value!r}; choose fp32, fp16 or bf16.")
    return name


@dataclass(frozen=True)
class Precision:
    requested: str
    effective: str

    @property
    def amp_enabled(self):
        return self.effective != "fp32"

    @property
    def autocast_dtype(self):
        return _DTYPES[self.effective]

    @property
    def grad_scaler_enabled(self):
        return self.effective == "fp16"

    @property
    def dtype_name(self):
        return str(self.autocast_dtype).removeprefix("torch.")

    def as_dict(self):
        return dict(requested=self.requested, effective=self.effective,
                    autocast_enabled=self.amp_enabled, dtype=self.dtype_name,
                    grad_scaler_enabled=self.grad_scaler_enabled)


def resolve_precision(value, device, enabled=True):
    requested = precision_name(value)
    device = torch.device(device)
    if not enabled or requested == "fp32" or device.type != "cuda":
        return Precision(requested, "fp32")
    if requested == "bf16":
        with torch.cuda.device(device):
            try:
                supported = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                supported = (torch.cuda.get_device_capability(device)[0] >= 8
                             and torch.cuda.is_bf16_supported())
        if not supported:
            raise RuntimeError("Native CUDA BF16 is unavailable. Select TEC_PRECISION=fp32 or fp16 explicitly; no automatic CUDA precision fallback is used.")
    return Precision(requested, requested)


def configure_precision_backends():
    global _BACKEND_API
    if _BACKEND_API is None:
        # Use one PyTorch API family to configure backend precision.
        if (hasattr(torch.backends.cuda.matmul, "fp32_precision")
                and hasattr(torch.backends.cudnn, "conv")
                and hasattr(torch.backends.cudnn.conv, "fp32_precision")):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
            _BACKEND_API = "fp32_precision"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            _BACKEND_API = "allow_tf32"
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    return backend_precision_settings()


def backend_precision_settings():
    if _BACKEND_API == "fp32_precision":
        matmul = torch.backends.cuda.matmul.fp32_precision
        convolution = torch.backends.cudnn.conv.fp32_precision
    else:
        matmul = "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"
        convolution = "tf32" if torch.backends.cudnn.allow_tf32 else "ieee"
    return dict(api=_BACKEND_API, fp32_matmul=matmul, fp32_convolution=convolution,
                fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)


def initialize_precision(value, device, enabled=True):
    policy = resolve_precision(value, device, enabled)
    configure_precision_backends()
    return policy


def autocast_precision(device, amp_enabled, amp_dtype=None):
    return initialize_precision(amp_dtype, device, amp_enabled)


def describe_precision(policy):
    return f"[Precision] {policy.as_dict()} backends={backend_precision_settings()}"


def ensure_finite_gradients(parameters, grad_norm=None):
    # A finite L2 norm implies all gradients used to compute it were finite.
    if grad_norm is not None:
        valid = torch.isfinite(grad_norm).all()
    else:
        gradients = [p.grad for p in parameters if p.grad is not None]
        if not gradients:
            raise RuntimeError("No parameter gradients were produced; optimizer update was not executed.")
        valid = torch.stack([torch.isfinite(g).all() for g in gradients]).all()
    if not bool(valid.item()):
        raise RuntimeError("Non-finite gradients before optimizer update. Parameters were not updated; enable TEC_DEBUG_NUMERICS=1 to diagnose the model.")
