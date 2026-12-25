import json, time, random, hashlib, math
from pathlib import Path
import numpy as np
import torch
import rescos as base
from teacher_plus_f1 import train as plus

def normalized(v, valid):
    return (v / v[valid].max().clamp_min(1e-08)).clamp(0, 1)

def correct_v3(t, y, x, ranges, valid):
    g = (normalized(base.grad(t), valid) - normalized(base.grad(x[:, :1]), valid)).abs()
    e = normalized((t - y).abs(), valid)
    z = t.clone()
    for i, (lo, hi) in enumerate(ranges):
        critical = t < 0.95 * hi if i >= 7 else t > lo
        active = valid & (x[:, i + 1:i + 2] > 0) & ((t < lo) | (t > hi) | (e > 0.2) | critical)
        r = ((lo - t).relu() / lo if lo > 0 else 0) + (t - hi).relu() / max(hi, 1e-06) + 0.5 * critical
        w = 0.3 * g + 0.5 * e + 0.2 * r
        z = torch.where(active, t + (1.2 if i >= 7 else 0.8) * w * (y - t), z)
    outside = valid & ~(x[:, 1:11] > 0).any(1, keepdim=True)
    return torch.where(outside, t + (0.3 * g + 0.7 * e) * (y - t), z)
