import hashlib
import importlib.util
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import rescos as base
from teacher_plus_f1 import train as plus
FILTERS = [8, 16, 32, 64]
LIMIT = 5.450723594427109

def load_v3():
    spec = importlib.util.spec_from_file_location('ctkd_v3_target', 'ctkd_v3_f1.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
v3 = load_v3()

def student():
    return base.DynUNet(spatial_dims=3, in_channels=13, out_channels=1, filters=FILTERS, kernel_size=[(3, 3, 5), (3, 3, 5), (3, 3, 1), (3, 3, 1)], strides=[1, 2, (2, 2, 1), (2, 2, 1)], upsample_kernel_size=[2, (2, 2, 1), (2, 2, 1)], norm_name=('INSTANCE', {'affine': True}), deep_supervision=False, res_block=True)
