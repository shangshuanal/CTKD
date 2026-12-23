"""LiTS17 3-seed CV. KiTS DynUNet plans, final teacher and voxel KL."""
import os,sys,json,random,hashlib,csv,argparse
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)

os.environ['MPLBACKEND']='Agg'
import numpy as np
import torch
from torch.nn import functional as F
from monai.networks.nets import DynUNet
from monai.inferers import sliding_window_inference
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import KFold,train_test_split
import nibabel as nib
from kits_loss import _soft_distillation_loss
from CTKD import CombinedLoss
torch.set_num_threads(4)
plans=json.loads(Path('kits_plans.json').read_text())
def roi(shape):
    plan=plans['teacher']
    step=np.prod(plan['strides'],axis=0)
    size=np.minimum(shape,plan['patch'])//step*step
    assert (size>=step).all()
    return tuple(map(int,size))
PATCH=roi((64,256,256))
def model(m):
    teacher=m=='teacher'
    a=plans['teacher' if teacher else 'student']
    net=DynUNet(spatial_dims=3,in_channels=1,out_channels=3,kernel_size=a['kernel_size'],
        strides=a['strides'],upsample_kernel_size=a['strides'][1:],filters=a['filters'],
        norm_name='instance',act_name='leakyrelu',deep_supervision=True,deep_supr_num=3,
        res_block=False,trans_bias=True,deep_supr_output='list')
    net.deep_supervision=teacher
    return net.cuda()
def splitmap():
    d={}
    for seed in [42]:
        for f,(pool,test) in enumerate(KFold(3,shuffle=True,random_state=seed).split(range(131))):
            tr,val=train_test_split(pool,test_size=.2,random_state=seed+f)
            assert len(set(tr)|set(val)|set(test))==131
            d[f's{seed}_f{f}']=[z.tolist() for z in (tr,val,test)]
    return d
def case(i):
    return [np.load(f'cache/{k}{i}.npy',mmap_mode='r') for k in ['ct','seg']]
class Patches(Dataset):
    def __init__(self,tr,seed):
        self.seed=seed
        self.pool={0:tr}
        for c in (1,2):
            self.pool[c]=[i for i in tr if len(np.load(f'cache/pos{i}_{c}.npy',mmap_mode='r'))]
            assert self.pool[c]
    def __len__(self):return 16*150
    def __getitem__(self,j):
        rng=np.random.default_rng(self.seed+j)
        c=(2,1,2,0)[j%4]
        idx=rng.choice(self.pool[c]); x,y=case(idx)
        start=[rng.integers(0,max(1,n-p+1)) for n,p in zip(y.shape,PATCH)]
        if c:
            pos=np.load(f'cache/pos{idx}_{c}.npy',mmap_mode='r')
            pt=np.unravel_index(rng.choice(pos),y.shape)
            start=[max(0,min(v-p//2,n-p)) for v,p,n in zip(pt,PATCH,y.shape)]
        box=tuple(slice(i,i+p) for i,p in zip(start,PATCH))
        u=x[box].astype(np.float32); v=y[box].copy()
        if len(u)<PATCH[0]:
            gap=PATCH[0]-len(u)
            pad=((gap//2,gap-gap//2),(0,0),(0,0))
            u=np.pad(u,pad); v=np.pad(v,pad)
        return torch.from_numpy(u)[None],torch.from_numpy(v)
@torch.no_grad()
def evaluate(net,ids):
    net.eval()
    scores=[]
    for i in ids:
        x,y=case(i)
        x=torch.from_numpy(x.astype(np.float32))[None,None].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=sliding_window_inference(x,PATCH,4,net,overlap=.5,mode='gaussian')
        pred=z.argmax(1)[0].cpu().numpy()
        scores.append([2*np.sum((pred==c)&(y==c))/n if (n:=np.sum(pred==c)+np.sum(y==c)) else np.nan for c in [1,2]])
    v=np.nanmean(scores,axis=0)
    return dict(liver=float(v[0]),tumor=float(v[1]),mean=float(v.mean()))
