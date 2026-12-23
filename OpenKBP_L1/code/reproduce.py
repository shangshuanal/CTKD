"""Portable front end for the archived L1 experiment. Run in code/."""
from pathlib import Path
import argparse, hashlib, json, torch
import numpy as np
import dose_multiseed_v4 as m

def prepare():
    manifest=[{k:[p.name for p in paths] for k,paths in zip(('train','validation'),fold)}
              for fold in m.base.splits(Path('provided-data'))]
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==m.SPLIT_SHA
    p=Path('rescos_T1_b2/splits.json')
    p.parent.mkdir(exist_ok=True)
    if p.exists(): assert m.jread(p)==manifest
    else: m.write(p,manifest)
    return m.check_code()

def evaluate(root,seed,fold,manifest):
    paths=sorted(Path('provided-data/test-pats').glob('pt_*'))
    ids={int(p.name[3:]) for p in paths}
    assert len(paths)==len(ids)==100 and not ids.intersection(int(q[3:]) for f in manifest for q in f['train']+f['validation'])
    models,lock={},{}
    for name in ['Teacher','Student','KD','CTKD','LS','Robust','TA']:
        stage='main' if name in ('Teacher','Student','KD','CTKD') else 'baseline'
        d=root/stage/f's{seed}/fold{fold}'/('TA/Student' if name=='TA' else name)
        cfg=m.jread(d/'config.json')
        assert (cfg['seed'],cfg['fold'],cfg['split_sha'],cfg['order_seed'])==(seed,fold,m.SPLIT_SHA,seed)
        h=m.jread(d/'history.json')
        assert len(h)==100 and all(r['n']==80 for r in h)
        win=max((r for r in h if r['mae_gy']<=m.LIMIT),key=lambda r:r['gamma'])
        ck=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
        assert ck['rec']==win
        net=m.plus.teacher() if name=='Teacher' else m.wide.student()
        net.load_state_dict(ck['model'])
        models[name]=net.to(device='cuda',memory_format=torch.channels_last_3d).eval()
        lock[name]=dict(epoch=win['epoch'],sha=m.digest(d/'best.pt'),val=win['gamma'])
    out=root/'test'
    out.mkdir(exist_ok=True)
    if (out/'lock.json').exists(): assert m.jread(out/'lock.json')==lock
    else: m.write(out/'lock.json',lock)
    scores=[]
    with torch.inference_mode():
        for p in paths:
            item=m.base.load(p)
            x=m.plus.prepare(item)[:,:13].cuda().contiguous(memory_format=torch.channels_last_3d)
            row=[float(m.base.gamma(net(x)*70,item)) for net in models.values()]
            assert all(0<=v<=100 for v in row)
            scores.append(row)
    result=dict(zip(models,np.mean(scores,axis=0).tolist()))
    m.write(out/'summary.json',result)
    print(result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','main','baseline','test'])
    parser.add_argument('--seed',type=int,choices=[42,143,3407],required=True)
    parser.add_argument('--fold',type=int,choices=[1,2,3],required=True)
    args=parser.parse_args()
    assert __debug__
    torch.set_num_threads(1)
    manifest=prepare()
    seed,fold=args.seed,args.fold
    root=Path('runs')/f's{seed}_f{fold}'
    if args.stage=='check':
        print('Verified sources and split',m.SPLIT_SHA)
        raise SystemExit
    assert torch.cuda.device_count()==1
    root.mkdir(parents=True,exist_ok=True)
    if args.stage=='main':
        (root/'main'/f's{seed}').mkdir(parents=True,exist_ok=True)
        m.run_seed(seed,[fold],root/'main',100,False)
    elif args.stage=='baseline':
        if seed==143: import dose_baselines_s143 as b
        else: import dose_baselines as b
        b.ROOT=root/'baseline'
        b.teacher_dir=lambda s,f: root/'main'/f's{s}/fold{f}/Teacher'
        assert (b.teacher_dir(seed,fold)/'best.pt').exists()
        b.run_seed(seed,[fold],100)
    else: evaluate(root,seed,fold,manifest)
