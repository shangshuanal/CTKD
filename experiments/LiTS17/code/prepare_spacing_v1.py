from prepare_native import root, out, Path, os, zipfile, json, np
from scipy.ndimage import affine_transform
from sklearn.model_selection import KFold,train_test_split
from concurrent.futures import ThreadPoolExecutor
import hashlib
pool,test=next(KFold(3,shuffle=True,random_state=42).split(range(131)))
tr,val=train_test_split(pool,test_size=.2,random_state=42)
dest=Path(__file__).resolve().parent
def convert(i):
    part='test_holdout' if i in test else 'development'
    path=dest/part/f'case_{i:03d}.npz'
    if path.exists():return
    with np.load(out/path.name) as a:
        x,y,A=a['ct_hu'],a['seg'],a['affine_xyz']
        mismatch=not np.allclose(a['original_ct_affine'],a['original_seg_affine'],atol=.001)
    assert x.shape==y.shape and np.isfinite(x).all()
    sp=np.linalg.norm(A[:3,:3],axis=0)[::-1]
    step=np.array([2.,1.5,1.5])/sp
    size=np.ceil(np.array(x.shape)/step).astype(int)
    offset=(np.array(x.shape)-1-(size-1)*step)/2
    def warp(v,k,typ):
        return affine_transform(v,np.diag(step),offset,tuple(size),order=k,mode='nearest',output=typ)
    ct=warp(x,1,np.float32)
    seg=warp(y,0,np.uint8)
    assert np.isin(seg,[0,1,2]).all() and np.isfinite(ct).all()
    old=np.count_nonzero(y==2);new=np.count_nonzero(seg==2)
    info=dict(index=int(i),old=int(old),new=int(new),mismatch=mismatch,shape=size.tolist(),liverHU=float(np.median(ct[seg==1])),volume_ratio=float((new*4.5)/(old*np.prod(sp))) if old else None)
    path.with_suffix('.json').write_text(json.dumps(info))
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,ct=((ct+100)/500).astype(np.float16),seg=seg,spacing_zyx=[2.,1.5,1.5])
    os.replace(path.with_suffix('.tmp'),path)
if __name__=='__main__':
    for part,idx in [('development',list(tr)+list(val)),('test_holdout',list(test))]:
        folder=dest/part
        folder.mkdir(exist_ok=True,parents=True)
        with ThreadPoolExecutor(3) as pool:
            for j,_ in enumerate(pool.map(convert,idx)):
                if j%10==9:print(part,j+1,flush=True)
        paths=sorted(folder.glob('*.npz'))
        assert len(paths)==len(idx)
        if part=='development':
            rows=[json.loads(p.with_suffix('.json').read_text()) for p in paths]
            print('lost',sum(bool(r['old'] and not r['new']) for r in rows),'liverHU',np.percentile([r['liverHU'] for r in rows],[0,50,100]),'header review HU',[r['liverHU'] for r in rows if r['mismatch']],flush=True)
        with zipfile.ZipFile(dest/(part+'.zip'),'w',compression=zipfile.ZIP_STORED) as z:
            for p in paths:z.write(p,p.name)
            z.writestr('SHA256SUMS',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in paths))
        print('ready',part,sum(p.stat().st_size for p in paths),flush=True)
