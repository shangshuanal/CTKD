"""3D 16-view CBCT to CT reconstruction, paired by patient and slice, 3-fold CV.

CBCT input: <cbct-root>/{train,val,test}/<patient>/*.npy, key ``in_img`` [256,256].
CT target:  <ct-root>/<patient>/*.npy, key ``out_img`` [512,512], area-downsampled to 256.
Original train/val/test folder labels under the CBCT root are intentionally ignored.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random
import pathlib
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

# Full-volume validation is expensive: validate every few epochs and batch
# sliding-window patches together. The final epoch is always validated.
VALIDATE_EVERY = 5
VALIDATION_BATCH_SIZE = 4


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'pathlib._local' and name in {
            'Path', 'WindowsPath', 'PosixPath', 'PurePath', 'PureWindowsPath', 'PurePosixPath'
        }:
            return getattr(pathlib, name)
        return super().find_class(module, name)


class _CheckpointPickle:
    Unpickler = _CheckpointUnpickler
    load = staticmethod(pickle.load)


def load_checkpoint(path, map_location='cpu'):
    return torch.load(path, map_location=map_location, pickle_module=_CheckpointPickle,
                      weights_only=False)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def core(m):
    return m.module if isinstance(m, nn.DataParallel) else m


def files_by_slice(folder):
    fs = list(folder.glob('*.npy'))
    out = {}
    for f in fs:
        try:
            sid = int(f.stem)
        except ValueError:
            continue
        if sid in out:
            raise ValueError(f'{folder}: duplicate slice id {sid}')
        out[sid] = f
    if not out or sorted(out) != list(range(len(out))):
        raise ValueError(f'{folder}: slice filenames must be continuous 0..N-1; got {len(out)}')
    return out


def patient_dirs(root):
    """Find NPY-containing directories recursively, ignoring split folder names."""
    found = {}
    duplicates = {}
    for f in root.rglob('*.npy'):
        folder = f.parent
        pid = folder.name
        if pid in found and found[pid] != folder:
            duplicates.setdefault(pid, {found[pid]})
            duplicates[pid].add(folder)
        else:
            found[pid] = folder
    if duplicates:
        examples = {k: [str(x) for x in v] for k, v in list(duplicates.items())[:5]}
        raise ValueError(f'Duplicate CBCT patient folder names across splits: {examples}')
    return found


def downsample_ct_512_to_256(img, path):
    img = np.asarray(img, dtype=np.float32)
    if img.shape == (512, 512):
        # Exact 2x2 area average; reduces aliasing compared with point subsampling.
        img = img.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    elif img.shape != (256, 256):
        raise ValueError(f'{path}: CT out_img must be 512x512 (or already 256x256), got {img.shape}')
    return img


def load_case_volume(cbct_folder, ct_folder):
    cbct_files = files_by_slice(cbct_folder)
    ct_files = files_by_slice(ct_folder)
    if sorted(cbct_files) != sorted(ct_files):
        raise ValueError(f'Slice ID mismatch for patient {cbct_folder.name}: CBCT={len(cbct_files)}, CT={len(ct_files)}')
    xs, ys = [], []
    for sid in sorted(cbct_files):
        cp, tp = cbct_files[sid], ct_files[sid]
        cd = np.load(cp, allow_pickle=True).item()
        td = np.load(tp, allow_pickle=True).item()
        if not isinstance(cd, dict) or 'in_img' not in cd:
            raise ValueError(f'{cp}: expected dict containing in_img')
        if not isinstance(td, dict) or 'out_img' not in td:
            raise ValueError(f'{tp}: expected dict containing out_img')
        if int(cd.get('slice_id', sid)) != sid or int(td.get('slice_id', sid)) != sid:
            raise ValueError(f'Slice ID metadata mismatch for patient {cbct_folder.name}, slice {sid}')
        x = np.asarray(cd['in_img'], dtype=np.float32)
        y = downsample_ct_512_to_256(td['out_img'], tp)
        if x.shape != (256, 256):
            raise ValueError(f'{cp}: CBCT in_img must be 256x256, got {x.shape}')
        xs.append(x); ys.append(y)
    x, y = np.stack(xs), np.stack(ys)
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError(f'Paired volume shape mismatch: CBCT {x.shape}, CT {y.shape}')
    return np.clip(x, 0, 1), np.clip(y, 0, 1)


class VolumePatches(Dataset):
    def __init__(self, records, patch=(32, 128, 128), patches_per_case=8, augment=True):
        self.records = list(records); self.patch = tuple(patch); self.ppc = patches_per_case
        self.augment = augment; self.cache_key = None; self.cache = None

    def __len__(self):
        return len(self.records) * self.ppc

    def __getitem__(self, i):
        record = self.records[i // self.ppc]
        key = record[0]
        if key != self.cache_key:
            self.cache = load_case_volume(record[1], record[2]); self.cache_key = key
        x, y = self.cache; z, h, w = x.shape; pz, py, px = self.patch
        starts = [random.randint(0, max(0, n-p)) for n, p in zip((z,h,w), self.patch)]
        slices = tuple(slice(s, min(s+p,n)) for s,p,n in zip(starts,self.patch,(z,h,w)))
        x=x[slices]; y=y[slices]
        pad=[(0,max(0,p-a)) for p,a in zip(self.patch,x.shape)]
        x=np.pad(x,pad,mode='edge'); y=np.pad(y,pad,mode='edge')
        if self.augment:
            for axis in range(3):
                if random.random()<.5: x=np.flip(x,axis).copy(); y=np.flip(y,axis).copy()
        return torch.from_numpy(x[None].copy()), torch.from_numpy(y[None].copy())


class Block3D(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.net=nn.Sequential(nn.Conv3d(a,b,3,padding=1,bias=False),nn.InstanceNorm3d(b,affine=True),nn.LeakyReLU(.01,inplace=True),nn.Conv3d(b,b,3,padding=1,bias=False),nn.InstanceNorm3d(b,affine=True),nn.LeakyReLU(.01,inplace=True))
    def forward(self,x): return self.net(x)


ASSISTANT_BASE = 4


class UNet3D(nn.Module):
    """Original teacher U-Net; module names stay checkpoint-compatible."""
    def __init__(self, base=8):
        super().__init__(); self.e1=Block3D(1,base); self.e2=Block3D(base,base*2); self.e3=Block3D(base*2,base*4); self.mid=Block3D(base*4,base*8); self.pool=nn.MaxPool3d(2); self.u3=nn.ConvTranspose3d(base*8,base*4,2,2); self.d3=Block3D(base*8,base*4); self.u2=nn.ConvTranspose3d(base*4,base*2,2,2); self.d2=Block3D(base*4,base*2); self.u1=nn.ConvTranspose3d(base*2,base,2,2); self.d1=Block3D(base*2,base); self.out=nn.Conv3d(base,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); m=self.mid(self.pool(c)); z=self.d3(torch.cat([self.u3(m),c],1)); z=self.d2(torch.cat([self.u2(z),b],1)); z=self.d1(torch.cat([self.u1(z),a],1)); return self.out(z)


class StudentUNet3D(nn.Module):
    """Two downsamplings, base width 8 in this experiment."""
    def __init__(self, base=4):
        super().__init__(); self.e1=Block3D(1,base); self.e2=Block3D(base,base*2); self.mid=Block3D(base*2,base*4); self.pool=nn.MaxPool3d(2); self.u2=nn.ConvTranspose3d(base*4,base*2,2,2); self.d2=Block3D(base*4,base*2); self.u1=nn.ConvTranspose3d(base*2,base,2,2); self.d1=Block3D(base*2,base); self.out=nn.Conv3d(base,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); m=self.mid(self.pool(b)); z=self.d2(torch.cat([self.u2(m),b],1)); z=self.d1(torch.cat([self.u1(z),a],1)); return self.out(z)


class CTKDDiscriminator3D(nn.Module):
    """3D counterpart of the source CTKD quality-map discriminator."""
    def __init__(self, in_channels=1, base_channels=8):
        super().__init__()
        # Keep the source's three-level encoder/decoder and per-voxel output.
        # GroupNorm is stable for small 3D patch batches.
        def block(cin, cout, stride=1):
            groups = min(8, cout)
            while cout % groups:
                groups -= 1
            return nn.Sequential(
                nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False),
                nn.GroupNorm(groups, cout), nn.LeakyReLU(.01, inplace=True),
            )
        self.enc1 = block(in_channels, base_channels)
        self.enc2 = block(base_channels, base_channels*2, 2)
        self.enc3 = block(base_channels*2, base_channels*4, 2)
        self.enc4 = block(base_channels*4, base_channels*8, 2)
        self.dec3 = block(base_channels*8, base_channels*4)
        self.dec2 = block(base_channels*4, base_channels*2)
        self.dec1 = block(base_channels*2, base_channels)
        self.out = nn.Sequential(nn.Conv3d(base_channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        sizes = [x.shape[2:]]
        a = self.enc1(x); sizes.append(a.shape[2:])
        b = self.enc2(a); sizes.append(b.shape[2:])
        c = self.enc3(b); d = self.enc4(c)
        z = self.dec3(F.interpolate(d, size=c.shape[2:], mode='trilinear', align_corners=False)) + c
        z = self.dec2(F.interpolate(z, size=b.shape[2:], mode='trilinear', align_corners=False)) + b
        z = self.dec1(F.interpolate(z, size=a.shape[2:], mode='trilinear', align_corners=False)) + a
        z = F.interpolate(z, size=sizes[0], mode='trilinear', align_corners=False)
        return self.out(z)


class CTKDFusion3D:
    """Correct teacher output toward real CT where the discriminator rejects it."""
    def __init__(self, sigma=1.0, delta=0.2):
        self.sigma = float(sigma)
        self.delta = float(delta)

    def _smooth_weight(self, weight):
        if self.sigma <= 0:
            return weight
        # Same separable Gaussian construction as the 2D source, extended to Z/Y/X.
        k = int(2 * np.ceil(2 * self.sigma) + 1)
        coord = torch.arange(k, device=weight.device, dtype=weight.dtype) - (k - 1) / 2
        g = torch.exp(-(coord ** 2) / (2 * self.sigma ** 2))
        g = g / g.sum()
        c = weight.shape[1]
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = k
            kernel = g.reshape(1, 1, *shape).expand(c, 1, *shape).contiguous()
            padding = [0, 0, 0]
            padding[axis] = k // 2
            pads=[p for p in reversed(padding) for _ in range(2)]
            weight=F.conv3d(F.pad(weight,pads,mode='reflect'),kernel,groups=c)
        return weight

    def correct_teacher(self, teacher, target, discriminator_output):

        weight = self._smooth_weight(1.0 - discriminator_output)
        base = teacher
        residual = target - base
        if self.delta > 0:
            residual = residual.clamp(-self.delta, self.delta)
        return (base + weight * residual).clamp(0, 1), weight


@torch.no_grad()
def evaluate(model, records, device, patch=(32,128,128), overlap=.5, batch=1):
    model.eval(); total_sse=0.; total_n=0; case_psnr=[]; pz,py,px=patch
    strides=[max(1,int(p*(1-overlap))) for p in patch]
    for record in tqdm(records,desc='Sliding-window evaluation',leave=False,unit='case'):
        x,y=load_case_volume(record[1],record[2]); z,h,w=x.shape; pred=np.zeros((z,h,w),np.float32); weight=np.zeros_like(pred)
        axes=[]
        for n,p,s in zip((z,h,w),patch,strides): axes.append(sorted(set(list(range(0,max(1,n-p+1),s))+[max(0,n-p)])))
        coords=[(zz,yy,xx) for zz in axes[0] for yy in axes[1] for xx in axes[2]]
        for j in range(0,len(coords),batch):
            bc=coords[j:j+batch]; blocks=[]; shapes=[]
            for zz,yy,xx in bc:
                block=x[zz:min(z,zz+pz),yy:min(h,yy+py),xx:min(w,xx+px)]; sh=block.shape; shapes.append(sh)
                block=np.pad(block,[(0,pz-sh[0]),(0,py-sh[1]),(0,px-sh[2])],mode='edge'); blocks.append(block)
            q=model(torch.from_numpy(np.stack(blocks)[:,None]).to(device)).float().cpu().numpy()[:,0]
            for k,(zz,yy,xx) in enumerate(bc):
                sz,sy,sx=shapes[k]; pred[zz:zz+sz,yy:yy+sy,xx:xx+sx]+=q[k,:sz,:sy,:sx]; weight[zz:zz+sz,yy:yy+sy,xx:xx+sx]+=1
        pred=pred/np.maximum(weight,1); diff=pred-y; sse=float(np.square(diff).sum()); n=y.size; total_sse+=sse; total_n+=n; case_psnr.append(10*np.log10(1.0/(sse/n+1e-12)))
    return dict(mse=total_sse/total_n,psnr=float(np.mean(case_psnr)),cases=len(case_psnr),sse=total_sse,voxels=int(total_n),case_psnr=[float(v) for v in case_psnr])


def check(ok,msg):
    if not ok: raise SystemExit(msg)

import os, statistics, io, traceback
ROOT=Path(__file__).resolve().parent
import math
OLD=ROOT/'runs_cbct_cv3_heldout_v1'
OUT=ROOT/'runs_cbct_A_clean_v1'
CLEAN=OUT
OUT=ROOT/'runs_cbct_DT_MR_v1'
METHODS=('ctkd_dt',)

def rates(n):
    return [1e-6+(1e-4-1e-6)*.5*(1+math.cos(math.pi*i/(n-1))) for i in range(n)]

def make_disc():
    return CTKDDiscriminator3D()

def objective(p,y,z):
    hard=F.mse_loss(p,y)
    return hard if z is None else .5*hard+.5*F.mse_loss(p,z)

@torch.no_grad()
def localization(m,teacher,d,va,dev,cfg,out,tag):
    seed_all(cfg['seed']*1000+cfg['fold'])
    ds=VolumePatches(va,tuple(cfg['patch']),2,False)
    d.eval()
    rows=[]
    for i in range(len(va)):
        x,y=[torch.stack(z).to(dev) for z in zip(ds[2*i],ds[2*i+1])]
        t=teacher(x).clamp(0,1)
        inp=t
        _,w=CTKDFusion3D(1.,.2).correct_teacher(t,y,d(inp))
        e=(t-y).abs().flatten()
        w=w.flatten()
        high=w.topk(max(1,w.numel()//10)).indices
        wc=w-w.mean()
        ec=e-e.mean()
        rows.append(dict(case_index=i,corr=float(wc.dot(ec)/(wc.norm()*ec.norm()+1e-12)),
            enrichment=float(e[high].mean()/(e.mean()+1e-12)),mean_w=float(w.mean()),
            std_w=float(w.std()),high_error_hit=float((e[high]>=torch.quantile(e,.9)).float().mean())))
    d.train()
    save(out/('localization_'+tag+'.csv'),rows)
    return {k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!='case_index'}

def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.pt':
        torch.save(obj,tmp)
    elif path.suffix=='.csv':
        with tmp.open('w',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(obj[0]))
            w.writeheader()
            w.writerows(obj)
    else:
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    os.replace(tmp,path)

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def fixed(path,obj):
    if path.exists():check(read(path)==obj,'Incompatible settings or split: '+path.name)
    else:save(path,obj)

def split_indices(n,seed):
    outer=np.array_split(np.random.RandomState(seed).permutation(n),3)
    seen=[]
    for fold,test in enumerate(outer,1):
        rest=np.concatenate([x for i,x in enumerate(outer,1) if i!=fold])
        rest=np.random.RandomState(seed+fold).permutation(rest)
        k=int(np.ceil(.2*len(rest)))
        parts=[rest[k:].tolist(),rest[:k].tolist(),test.tolist()]
        check(sorted(sum(parts,[]))==list(range(n)),'Invalid split')
        seen.extend(parts[2])
        yield fold,parts
    check(sorted(seen)==list(range(n)),'Outer test coverage error')

def model_for(m):
    if m=='teacher': return UNet3D(base=16)
    if m=='assistant': return UNet3D(base=8)
    return StudentUNet3D(base=8)

def fit(m,base,sets,cfg,dev,ref,teacher):
    tr,va,te=sets
    folder=lambda name:base/name/('fold_%d'%cfg['fold'])
    out=folder(m)
    out.mkdir(parents=True,exist_ok=True)
    bestfile=out/'best.pt'
    last=out/'last.pt'
    final=out/'validation.json'
    sig=sha([cfg,m])
    if final.exists():
        result=read(final)
        check(result['config_hash']==sig and bestfile.is_file() and result['method']==m,'Completed run mismatch')
        print('SKIP',m,'completed',flush=True)
        return result
    seed=cfg['seed']
    seed_all(seed)
    model=model_for(m)
    init=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    if ref:check(init==ref['init'],'Initial parameters differ')
    model.to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=1e-5)
    correcting=m.startswith('ctkd')
    if correcting:
        disc=make_disc().to(dev)
        dopt=torch.optim.Adam(disc.parameters(),lr=5e-5)
        fusion=CTKDFusion3D(1.,.2)
    patch=tuple(cfg['patch'])
    gen=torch.Generator()
    loader=DataLoader(VolumePatches(tr,patch,cfg['patches_per_case'],True),
        batch_size=cfg['batch_size'],shuffle=True,num_workers=cfg['workers'],
        pin_memory=dev.type=='cuda',generator=gen)
    history=[]
    best=float('inf')
    best_ep=0
    if last.exists():
        state=load_checkpoint(last)
        check(state['config_hash']==sig and state['method']==m and state['init']==init,'Resume mismatch')
        model.load_state_dict(state['state_dict'])
        opt.load_state_dict(state['optimizer'])

        history,best,best_ep=state['history'],state['best'],state['best_ep']
        if correcting:
            disc.load_state_dict(state['disc'])
            dopt.load_state_dict(state['dopt'])
        del state
    print(m,'params',sum(p.numel() for p in model.parameters()),'start',len(history)+1,'init',init[:10],flush=True)
    def evaluate_set(records):
        metrics=evaluate(model,records,dev,patch,cfg['overlap'],batch=cfg['inference_batch_size'])
        check(np.isfinite(metrics['mse']) and np.isfinite(metrics['psnr']),'Invalid evaluation')
        return metrics
    for ep in range(len(history)+1,cfg['epochs']+1):
        # Independent epoch seeds ensure exact sampler replay even after interruption.
        es=seed*100000+cfg['fold']*1000+ep
        seed_all(es)
        gen.manual_seed(es)
        model.train()
        digest=hashlib.blake2b(digest_size=16)
        losses=[]; ws=[]; ds=[]
        lr=cfg['rates'][ep-1]
        for group in opt.param_groups:group['lr']=lr
        if ref:check(lr==ref['lrs'][ep-1],'LR mismatch')
        peaks=[]; clipped=[]
        for x,y in loader:
            digest.update(x.numpy()); digest.update(y.numpy())
            x,y=x.to(dev,non_blocking=True),y.to(dev,non_blocking=True)
            t=None
            if m!='student':
                with torch.no_grad():
                    raw=teacher(x)
                    t=raw.clamp(0,1)
                    clipped.append(float((raw!=t).float().mean()))
                    peaks.append(float((t-y).abs().max()))
            if correcting:
                inp=t
                err=(t-y).abs()
                quality=(1-err/(err.max()+1e-8)).clamp(0,1)
                dopt.zero_grad(set_to_none=True)
                dl=F.mse_loss(disc(inp),quality)
                dl.backward()
                dopt.step()
                with torch.no_grad():
                    t,w=fusion.correct_teacher(t,y,disc(inp))
                ws.append(w.mean().item());ds.append(dl.item())
            opt.zero_grad(set_to_none=True)
            pred=model(x)
            loss=objective(pred,y,t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        batch_hash=digest.hexdigest()
        if ref:check(batch_hash==ref['hashes'][ep-1],f'Patch mismatch epoch {ep}')
        vm={}
        if ep%cfg['validate_every']==0 or ep==cfg['epochs']:
            vm=evaluate_set(va)

            if vm['mse']<best:
                best,best_ep=vm['mse'],ep
                state=dict(method=m,config_hash=sig,config=cfg,epoch=ep,val=vm,state_dict=model.state_dict())
                if correcting:state['discriminator_state_dict']=disc.state_dict()
                save(bestfile,state)
            print(f"{m} {ep}/{cfg['epochs']} val PSNR={vm['psnr']:.4f} MSE={vm['mse']:.8f} best={best_ep}",flush=True)
        history.append(dict(epoch=ep,lr=lr,train_loss=float(np.mean(losses)),val_psnr=vm.get('psnr'),
            val_mse=vm.get('mse'),train_w_mean=float(np.mean(ws)) if ws else None,
            train_d_loss=float(np.mean(ds)) if ds else None,batch_hash=batch_hash,
            clip_fraction=float(np.mean(clipped)) if clipped else None,
            peak_mean=float(np.mean(peaks)) if peaks else None,peak_std=float(np.std(peaks)) if peaks else None))
        state=dict(method=m,init=init,config_hash=sig,history=history,best=best,best_ep=best_ep,
                   state_dict=model.state_dict(),optimizer=opt.state_dict())
        if correcting:state.update(disc=disc.state_dict(),dopt=dopt.state_dict())
        save(last,state)
        save(out/'history.csv',history)
        if correcting and ep==10:
            print(m,localization(m,teacher,disc,va,dev,cfg,out,'ep10'),flush=True)
    ck=load_checkpoint(bestfile)
    check(ck['config_hash']==sig and ck['epoch']==best_ep and ck['method']==m,'Best checkpoint mismatch')
    model.load_state_dict(ck['state_dict'])
    loc={}
    if correcting:
        disc.load_state_dict(ck['discriminator_state_dict'])
        loc=localization(m,teacher,disc,va,dev,cfg,out,'best')
    result=dict(method=m,config_hash=sig,init=init,hashes=[r['batch_hash'] for r in history],
        lrs=[r['lr'] for r in history],best_epoch=best_ep,selection_metric='val_mse',validation=ck['val'],localization=loc)
    save(final,result)
    return result

def run(root,old,out,seed,fold,dev,mode):
    rel=f'fold_{fold}'
    base=out/f'seed_{seed}'
    base.mkdir(parents=True,exist_ok=True)
    src=old/base.name
    cfg=read(src/f'config_fold_{fold}.json')
    check(cfg['seed']==seed and cfg['fold']==fold and cfg['lr']==1e-4 and cfg['epochs']==100
        and cfg['student_width']==8 and cfg['student_downsamplings']==2 and not cfg['deep_supervision']
        and cfg['ctkd']==dict(sigma=1.,delta=.2,padding='reflect',additive_skips=True,alpha=.5,frequency=False),'Source config mismatch')
    cb=patient_dirs(root/'16')
    ct={d.name:d for d in (root/'32ViewPairToFull').iterdir() if d.is_dir() and any(d.glob('*.npy'))}
    ids=sorted(random.Random(42).sample(sorted(set(cb)&set(ct)),100))
    parts=dict(split_indices(100,seed))[fold]
    check(sha([ids,parts])==cfg['split_sha256'],'Cohort or split changed')
    sets=[[(ids[i],cb[ids[i]],ct[ids[i]]) for i in group] for group in parts]
    path=src/'teacher'/rel/'best.pt'
    clean=CLEAN/base.name
    orig=read(clean/(rel+'_config.json'))
    check(all(orig[k]==v for k,v in cfg.items() if k!='protocol') and orig['protocol']=='A_clean_v1' and
          orig['teacher_sha256']==hashlib.sha256(path.read_bytes()).hexdigest() and
          orig['rates']==rates(100) and orig['disc_lr']==5e-5 and orig['target_clip']==[0,1],'Reference mismatch')
    ref=read(clean/'student'/rel/'validation.json')
    check(ref['config_hash']==sha([orig,'student']) and ref['lrs']==orig['rates'] and len(ref['hashes'])==100,'Student mismatch')
    teacher=None
    conf=base/(rel+'_config.json')
    if mode=='check':return
    if mode!='test' and not (base/METHODS[0]/rel/'validation.json').exists():
        ck=load_checkpoint(path)
        check(ck['method']=='teacher' and ck['config_hash']==sha(cfg),'Teacher mismatch')
        teacher=model_for('teacher')
        teacher.load_state_dict(ck['state_dict'])
        teacher.to(dev).eval().requires_grad_(False)
    cfg=dict(orig,protocol='DT_MR_v1',disc_inputs={'ctkd_dt':['T']},quality='1-e/(batch_max+1e-8)',disc_loss='MSE')
    fixed(conf,cfg)
    print(mode,seed,rel,'CTKD',flush=True)
    rows=[]
    for m in METHODS:
        folder=base/m/rel
        if mode=='test':
            check((folder/'validation.json').exists(),'Run validation phase first')
        j=fit(m,base,sets,cfg,dev,ref,teacher)
        if ref is None:ref=j
        check(j['init']==ref['init'] and j['hashes']==ref['hashes'] and j['lrs']==cfg['rates'],'Training alignment mismatch')
        if mode=='test':
            p=folder/'test_metrics.json'
            if not p.exists():
                best=load_checkpoint(folder/'best.pt')
                check(best['config_hash']==j['config_hash'] and best['epoch']==j['best_epoch'],'Test checkpoint mismatch')
                model=model_for(m)
                model.load_state_dict(best['state_dict'])
                test=evaluate(model.to(dev),sets[2],dev,tuple(cfg['patch']),cfg['overlap'],batch=cfg['inference_batch_size'])
                save(p,dict(j,config=cfg,test=test))
            report=read(p)
            check(report['config_hash']==j['config_hash'],'Test mismatch')
            v=report['test']
        else:v=j['validation']
        rows.append(dict(method='CTKD',epoch=j['best_epoch'],psnr=v['psnr'],mse=v['mse'],
                         **{k:j['localization'].get(k) for k in ('corr','enrichment','mean_w')}))
    save(base/(rel+'_'+mode+'.csv'),rows)
    print(mode,'method  epoch   PSNR      MSE        val_corr  val_enrich  val_meanW')
    for row in rows:
        print(row['method'].ljust(10),row['epoch'],*(f'{v:.7f}' if v is not None else '-' for v in list(row.values())[2:]))
    return rows[0]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    dev=torch.device(args.device)
    check(dev.type=='cuda' and torch.cuda.is_available(),'CUDA required')
    print('GPU count',torch.cuda.device_count(),dev,torch.cuda.get_device_name(dev),OUT,flush=True)
    jobs=[(s,f) for s in (52,42,62) for f in (1,2,3)]
    for mode in ('check','validation','test'):
        rows=[]
        for s,f in jobs:
            r=run(ROOT,OLD,OUT,s,f,dev,mode)
            if r: rows.append(dict(seed=s,fold=f,**r))
        if rows:
            save(OUT/(mode+'_all.csv'),rows)
            print(mode,'Mean PSNR / MSE',*(round(statistics.mean(r[k] for r in rows),8) for k in ('psnr','mse')),flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:raise SystemExit('Interrupted. Repeat command to resume.')
    except Exception as exc:
        loc=traceback.extract_tb(exc.__traceback__)[-1]
        msg='CUDA out of memory' if 'out of memory' in str(exc).lower() else type(exc).__name__
        raise SystemExit(f'{msg} at {Path(loc.filename).name} line {loc.lineno}. Case details hidden.')
