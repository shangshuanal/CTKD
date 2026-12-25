import sys, json, csv,os,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'vendor'))
import nibabel as nib,numpy as np
root=Path('data')
out=root.parent/'LiTS17_native_v1'
def process(i):
    dest=out/f'case_{i:03d}.npz'
    meta=dest.with_suffix('.json')
    if dest.exists() and meta.exists():return json.loads(meta.read_text())
    a=nib.load(root/'ct'/f'volume-{i}.nii')
    b=nib.load(root/'seg'/f'segmentation-{i}.nii')
    assert a.shape==b.shape
    mismatch=not np.allclose(a.affine,b.affine,atol=.001)
    y=np.asarray(b.dataobj)
    assert np.isin(y,[0,1,2]).all()
    y=y.astype(np.uint8)
    before=int((y==2).sum())
    # Preserve native CT array-index correspondence. Never flip label independently.
    transform=nib.orientations.io_orientation(a.affine)
    affine=a.affine@nib.orientations.inv_ornt_aff(transform,a.shape)
    def orient(v):return np.ascontiguousarray(nib.orientations.apply_orientation(v,transform).transpose(2,1,0))
    y=orient(y)
    x=np.asarray(a.dataobj)
    assert np.isfinite(x).all()
    x=np.clip(x.astype(np.float32),-100,400)
    if np.equal(x,np.rint(x)).all():x=x.astype(np.int16)
    x=orient(x)
    assert x.shape==y.shape and (y==2).sum()==before
    row=dict(index=i,z=x.shape[0],spacing_zyx=list(map(float,a.header.get_zooms()[::-1])),header_review=mismatch,tumor_voxels=before,hu_type=str(x.dtype))
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,ct_hu=x,seg=y,affine_xyz=affine,original_ct_affine=a.affine,original_seg_affine=b.affine)
    with np.load(tmp) as v:
        assert np.array_equal(v['ct_hu'],x) and np.array_equal(v['seg'],y)
    os.replace(tmp,dest)
    meta.write_text(json.dumps(row))
    return row
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    rows=[]
    for i in range(131):
        rows.append(process(i))
        if i%10==0:print('done',i+1,flush=True)
    (out/'manifest.json').write_text(json.dumps(rows,indent=2))
    print('COMPLETE',len(rows),'tumor cases',sum(r['tumor_voxels']>0 for r in rows))
