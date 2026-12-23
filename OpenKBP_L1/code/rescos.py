from pathlib import Path
import csv,json,random,time,os,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROIS='Brainstem SpinalCord RightParotid LeftParotid Esophagus Larynx Mandible PTV56 PTV63 PTV70'.split()
def splits(root):
    paths=sorted(p for g in ('train','validation') for p in (root/(g+'-pats')).glob('pt_*') if p.is_dir())
    assert len(paths)==len(set(p.name for p in paths))==240
    random.Random(42).shuffle(paths)
    return [(paths[:i]+paths[i+80:],paths[i:i+80]) for i in range(0,240,80)]

import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'dyn_lib'))
from monai.networks.nets import DynUNet
BATCH=2
GY=70.0


def load(p):
    def read(name,values=False):
        f=p/(name+'.csv')
        if not f.exists():
            assert name in ROIS
            return np.empty(0,np.int32)
        if values:
            a=np.loadtxt(f,delimiter=',',skiprows=1,dtype=np.float32,ndmin=2)
            v=np.zeros(128**3,np.float32)
            v[a[:,0].astype(int)]=a[:,1]
            return torch.from_numpy(v.reshape(1,1,128,128,128))
        return np.loadtxt(f,delimiter=',',skiprows=1,usecols=0,dtype=np.int32,ndmin=1)
    ct,y=read('ct',True),read('dose',True)
    ct.clamp_(0,4095).div_(4095.)
    ids=[read(n) for n in ROIS]
    mask=torch.zeros((128**3,10),dtype=torch.uint8)
    for i,k in enumerate(ids):
        mask[k,i]=1
    n=read('possible_dose_mask')
    assert len(n) and y.max()>0 and ct.max()>0
    vol=np.loadtxt(p/'voxel_dimensions.csv')
    return ct,y,mask.view(1,128,128,128,10).movedim(-1,1),ids,n,vol

def bounds(data,train):
    out=[]
    for i in range(10):
        vals=[]
        for p in train:
            _,y,_,ids,_,_=data[p]
            if len(ids[i]):
                z=y.numpy().ravel()[ids[i]]
                vals.append([z.min(),z.max()])
        out.append(np.mean(vals,axis=0,dtype=np.float64).tolist())
    assert np.isfinite(out).all()
    return out

def grad(x):
    a=x.new_tensor([1,2,1])
    k=a[:,None,None]*a[None,:,None]*x.new_tensor([-1,0,1])
    kernels=torch.stack([k,k.transpose(1,2),k.transpose(0,2)])[:,None]
    g=(F.conv3d(x,kernels,padding=1).square().sum(1,keepdim=True)+1e-6).sqrt()
    return g/g.max()


@torch.no_grad()
def gamma(pred,item,steps=10):
    # 3D global 3%/3mm, reference points inside possible dose mask above 10%.
    # Search a physical Cartesian lattice with 3/steps mm spacing, nearest first.
    y=item[1].to(pred.device).reshape(-1)
    indices=torch.as_tensor(item[4],device=y.device,dtype=torch.long)
    peak=y[indices].max()
    assert peak>0 and torch.isfinite(pred).all()
    indices=indices[y[indices]>=.1*peak]
    total=len(indices)
    assert total
    threshold=.03*peak
    bad=indices[(pred.flatten()[indices]-y[indices]).abs()>threshold]
    if not len(bad): return 100.
    spacing=pred.new_tensor(item[5]).flip(0)
    assert spacing.shape==(3,) and (spacing>0).all()
    # Trilinear interpolation is bounded by its corner values. Reject points
    # outside even the full bounding box of the 3 mm sphere, retaining failures.
    radii=tuple(int(np.ceil(3./v)) for v in item[5])
    kernel=tuple(2*r+1 for r in radii)
    high=F.max_pool3d(pred,kernel,1,radii).flatten()[bad]
    low=-F.max_pool3d(-pred,kernel,1,radii).flatten()[bad]
    margin=threshold+1e-4
    possible=(y[bad]<=high+margin)&(y[bad]>=low-margin)
    remaining=bad[possible]
    rejected=len(bad)-len(remaining)
    bad=remaining
    if not len(bad): return 100*(1-rejected/total)
    axis=torch.arange(-steps,steps+1,device=y.device)
    lattice=torch.cartesian_prod(axis,axis,axis)
    dist2=lattice.square().sum(1)
    order=dist2.argsort()
    order=order[(dist2[order]>0)&(dist2[order]<=steps**2)]
    offsets=lattice[order].float()*(3./steps)/spacing
    tol=(1-dist2[order].float()/steps**2).clamp_min(0).sqrt()*threshold
    pos=torch.stack((bad%128,(bad//128)%128,bad//16384),1).float()
    ref=y[bad]
    for i in range(0,len(order),128):
        if not len(ref): break
        grid=(pos[:,None,:]+offsets[None,i:i+128,:])*(2./127)-1
        valid=(grid.abs()<=1).all(-1)
        vals=F.grid_sample(pred,grid[None,None],mode='bilinear',align_corners=True)[0,0,0]
        fail=~(valid&((vals-ref[:,None]).abs()<=tol[None,i:i+128])).any(1)
        pos,ref=pos[fail],ref[fail]
    return 100*(1-(rejected+len(ref))/total)

def save(obj,p):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,p)

def inputs(item):
    ct,y,m,*_=item
    return torch.cat([ct.cuda(),m.cuda().float()],1).contiguous(memory_format=torch.channels_last_3d),y.cuda()






