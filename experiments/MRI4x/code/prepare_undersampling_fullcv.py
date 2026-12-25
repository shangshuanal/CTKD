"""Create a fixed-mask 4x MRI dataset cache covering every valid patient."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, json, hashlib
from pathlib import Path
import h5py
import numpy as np
import torch
from torchvision import transforms

ROOT=Path('data')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'cache_allpatients_4x_v1'); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    records=[]
    for i in range(1,3065):
        path=ROOT/f'{i}.mat'
        if not path.exists(): continue
        with h5py.File(path,'r') as f:
            if f['cjdata/image'].shape!=(512,512): continue
            pid=''.join(chr(int(v)) for v in np.asarray(f['cjdata/PID'][()]).flat).strip('\x00 ')
            if not pid: raise ValueError(f'Missing PID: {path}')
            records.append((i,pid,path))
    patients=sorted({pid for _,pid,_ in records})
    rng=np.random.default_rng(a.seed); mask=np.zeros(256,dtype=np.uint8); mask[118:138]=1
    remaining=np.flatnonzero(mask==0); mask[rng.choice(remaining,64-int(mask.sum()),replace=False)]=1
    a.output.mkdir(parents=True,exist_ok=False)
    transform=transforms.Compose([transforms.ToTensor(),transforms.Resize((256,256),antialias=True)])
    manifest=[]
    with h5py.File(a.output/'images.h5','w') as f:
        inputs=f.create_dataset('input',(len(records),256,256),dtype='f4',chunks=(1,256,256)); targets=f.create_dataset('target',(len(records),256,256),dtype='f4',chunks=(1,256,256)); f.create_dataset('mask',data=mask)
        for index,(sid,pid,path) in enumerate(records):
            with h5py.File(path,'r') as src: image=np.asarray(src['cjdata/image'][()],dtype=np.float32)
            lo,hi=image.min(),image.max()
            if hi>lo: image=(image-lo)/(hi-lo)
            image=transform(image)[0].numpy(); spectrum=np.fft.fftshift(np.fft.fft2(image)); zero=np.fft.ifft2(np.fft.ifftshift(spectrum*mask[:,None])); inputs[index]=np.abs(zero).astype('float32'); targets[index]=image
            manifest.append({'index':index,'slice_id':sid,'patient_id':pid})
            if (index+1)%200==0: print(f'{index+1}/{len(records)}',flush=True)
    config={'seed':a.seed,'acceleration':4,'sampled_lines':int(mask.sum()),'total_lines':256,'center_lines':20,'mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),'input':'magnitude zero-filled inverse FFT','target':'min-max normalized resized image','patient_count':len(patients),'patient_ids':patients,'slice_count':len(records),'all_valid_patients':True}
    (a.output/'manifest.json').write_text(json.dumps({'config':config,'records':manifest},indent=2),encoding='utf-8'); print(json.dumps(config,indent=2),flush=True)
if __name__=='__main__': main()
