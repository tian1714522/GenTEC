"""Bound intermediate allocations while preserving the native model operators.

Spatial operators already treat B*T as independent samples. Process those
samples in small batches. Temporal convolutions still see the complete T axis;
only their independent spatial-voxel batch is split by Z. Spatial normalization
keeps the complete Z/Y/X volume of each frame. No temporal/spatial halo, crop,
attention approximation, coordinate recomputation or precision conversion is
introduced. The native DDIM and native history update remain unchanged.
"""
from __future__ import annotations
from contextlib import contextmanager
import sys
from unittest.mock import patch
import torch
import torch.nn.functional as F


def _time_storage(value, frames):
    b,c,_,z,y,x=value.shape
    required=b*frames*c*z*y*x*value.element_size()
    if value.is_cuda and required>256*1024**2:
        free,_=torch.cuda.mem_get_info(value.device)
        if free<required+64*1024**2:torch.cuda.empty_cache()
    return value.new_empty(b,frames,c,z,y,x).permute(0,2,1,3,4,5)


@contextmanager
def bounded_memory(model, time_batch=4, height_batch=8):
    module=sys.modules[type(model).__module__]
    spatial=module._apply_spatial
    temporal=module._apply_temporal
    upsample=module.SpatialUpsample.forward
    silu=F.silu

    def owned_silu(x,inplace=False):
        # All SiLU sites in these audited models consume a fresh normalization,
        # convolution or linear output. In inference, reuse that owned buffer.
        return silu(x,inplace=True)

    def spatial_batched(operation,x):
        frames=x.shape[2]
        if isinstance(operation,torch.nn.Identity) or frames<=time_batch:
            return spatial(operation,x)
        result=None
        for start in range(0,frames,time_batch):
            stop=min(start+time_batch,frames)
            value=spatial(operation,x[:,:,start:stop])
            if result is None:result=_time_storage(value,frames)
            result[:,:,start:stop].copy_(value)
        return result

    def temporal_batched(operation,x):
        b,c,frames,z,y,x_size=x.shape
        if z<=height_batch:return temporal(operation,x)
        result=None
        for start in range(0,z,height_batch):
            stop=min(start+height_batch,z)
            value=temporal(operation,x[:,:,:,start:stop])
            if result is None:
                result=value.new_empty(b,z,y,x_size,value.shape[1],value.shape[2]).permute(0,4,5,1,2,3)
            result[:,:,:,start:stop].copy_(value)
        return result

    def upsample_batched(layer,x,target_spatial_shape):
        frames=x.shape[2]
        if frames<=time_batch:return upsample(layer,x,target_spatial_shape)
        result=None
        for start in range(0,frames,time_batch):
            stop=min(start+time_batch,frames)
            value=upsample(layer,x[:,:,start:stop],target_spatial_shape)
            if result is None:result=_time_storage(value,frames)
            result[:,:,start:stop].copy_(value)
        return result

    with patch.object(module,"_apply_spatial",new=spatial_batched),patch.object(module,"_apply_temporal",new=temporal_batched),patch.object(module.SpatialUpsample,"forward",new=upsample_batched),patch.object(F,"silu",new=owned_silu):
        yield
