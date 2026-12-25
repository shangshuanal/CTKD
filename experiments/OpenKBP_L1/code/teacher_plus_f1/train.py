import sys, json, math, random, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import rescos as base
sys.path.append(str(Path(__file__).resolve().parent / 'gamma_lib'))
from scipy.ndimage import distance_transform_edt
WIDTHS = [24, 48, 96, 192, 384]

def teacher():
    return base.DynUNet(spatial_dims=3, in_channels=13, out_channels=1, filters=WIDTHS, kernel_size=[3] * 5, strides=[1, 2, 2, 2, 2], upsample_kernel_size=[2] * 4, norm_name=('INSTANCE', {'affine': True}), deep_supervision=False, res_block=True)

def prepare(item):
    ct, y, m, _, indices, spacing = item
    regions = m.float()
    ptv = regions[:, 7:10]
    rx = (ptv * torch.tensor([56.0, 63.0, 70.0]).view(1, 3, 1, 1, 1)).amax(1, keepdim=True) / 70
    assert rx.max() == 1
    distance = distance_transform_edt(rx[0, 0].numpy() == 0, sampling=spacing)
    dist = torch.from_numpy(np.minimum(distance / 100.0, 1.0).astype('float32'))[None, None]
    valid = torch.zeros_like(y)
    valid.view(-1)[torch.as_tensor(indices, dtype=torch.long)] = 1
    return torch.cat([ct, regions, rx, dist, y / 70, valid], 1)

def translate(x, shift):
    out = torch.zeros_like(x)
    out[:, 12] = 1.0
    dst = tuple((slice(max(d, 0), 128 + min(d, 0)) for d in shift))
    src = tuple((slice(max(-d, 0), 128 - max(d, 0)) for d in shift))
    out[(slice(None), slice(None)) + dst] = x[(slice(None), slice(None)) + src]
    return out

def losses(z, a):
    y = a[:, 13:14]
    valid = a[:, 14:15]
    err = z - y

    def mean_masked(v, m):
        return ((v * m).sum((2, 3, 4)) / m.sum((2, 3, 4)).clamp_min(1)).mean()
    mae = mean_masked(err.abs(), valid)
    grad = 0.0
    for dim in (2, 3, 4):
        pair = valid.narrow(dim, 0, 127) * valid.narrow(dim, 1, 127)
        grad = grad + mean_masked(err.diff(dim=dim).abs(), pair) / 3
    masks = a[:, 1:11] * valid
    count = masks.sum((2, 3, 4))
    by_roi = (err.abs() * masks).sum((2, 3, 4)) / count.clamp_min(1)
    roi = (by_roi / (count > 0).sum(1, keepdim=True).clamp_min(1)).sum(1).mean()
    return (mae + 0.2 * grad + 0.3 * roi, mae, grad, roi)

def lr(step, warm, total):
    if step < warm:
        return 0.0002 * (step + 1) / warm
    return 1e-06 + (0.0002 - 1e-06) * 0.5 * (1 + math.cos(math.pi * (step - warm + 1) / (total - warm)))
