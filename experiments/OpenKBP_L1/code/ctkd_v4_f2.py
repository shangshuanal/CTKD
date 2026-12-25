import hashlib
import importlib.util
import inspect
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
LAMBDA = 2.0

def make_pointwise():
    s = inspect.getsource(base.gamma).replace('def gamma(', 'def pointwise(')
    s = s.replace('if not len(bad): return 100.', 'if not len(bad): return torch.ones_like(indices,dtype=torch.bool)')
    s = s.replace('remaining=bad[possible]', 'failed=torch.zeros_like(y,dtype=torch.bool); failed[bad[~possible]]=True; remaining=bad[possible]')
    s = s.replace('if not len(bad): return 100*(1-rejected/total)', 'if not len(bad): return ~failed[indices]')
    s = s.replace('pos,ref=pos[fail],ref[fail]', 'pos,ref,bad=pos[fail],ref[fail],bad[fail]')
    s = s.replace('return 100*(1-(rejected+len(ref))/total)', 'failed[bad]=True; return ~failed[indices]')
    env = dict(vars(base))
    exec(s, env)
    return env['pointwise']
