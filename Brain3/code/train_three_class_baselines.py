"""Matched three-class Student, LS, KD, CTKD and Robust KD baselines."""
from __future__ import annotations
import argparse,csv,json,os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="1"
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import train_label_smoothing as base
from teacher_h5 import three_class_teacher
from train_kd_ctkd import kd_loss,ctkd_loss
from train_dkd import dkd_loss

def main():
 p=argparse.ArgumentParser(); p.add_argument("--method",required=True,choices=["student","label","kd","ctkd","dkd"]); p.add_argument("--seed",type=int,required=True, choices=(62, 72, 82)); p.add_argument("--split-seed",type=int,default=42); p.add_argument("--split-protocol",choices=["tf-reproduction","patient-disjoint"],default="tf-reproduction"); p.add_argument("--epochs",type=int,default=100); p.add_argument("--workers",type=int,default=2); p.add_argument("--batch-size",type=int,default=8); p.add_argument("--learning-rate",type=float,default=1e-4); p.add_argument("--alpha",type=float,default=.5); p.add_argument("--temperature",type=float,default=1.); p.add_argument("--nckd-weight",type=float,default=2.); p.add_argument("--output",type=Path,default=Path("results")); p.add_argument('--teacher-checkpoint',type=Path); a=p.parse_args()
 base.seed_everything(a.seed); tr,va,te=base.three_class_splits(a.split_seed,a.split_protocol); opts=dict(batch_size=a.batch_size,num_workers=a.workers,pin_memory=True)
 a.teacher_checkpoint and __import__('teacher_h5').validate_teacher_split(a.teacher_checkpoint,(tr,va,te))
 if a.workers: opts.update(persistent_workers=True,prefetch_factor=2)
 train=DataLoader(base.ThreeClassMatDataset(tr),shuffle=True,drop_last=True,**opts); valid=DataLoader(base.ThreeClassMatDataset(va),shuffle=False,drop_last=True,**opts); test=DataLoader(base.ThreeClassMatDataset(te),shuffle=False,**opts)
 dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); student=base.ThreeClassStudent(); student.apply(base.initialize_like_keras); student=student.to(dev); teacher=None
 if a.method in ("kd","ctkd","dkd"): teacher,_=three_class_teacher(a.teacher_checkpoint); teacher=teacher.to(dev)
 class_weights=None
 ce=nn.CrossEntropyLoss(label_smoothing=.1 if a.method=="label" else 0.); opt=torch.optim.Adam(student.parameters(),lr=a.learning_rate,eps=1e-7); out=base.create_run_directory(a.output/"tf_matched"/"three-class"/a.method/f"seed_{a.seed}"); best,be,hist=-1.,0,[]; print(f"Using {torch.cuda.get_device_name(0)}; saving: {out}")
 val_losses=[]
 for e in tqdm(range(1,a.epochs+1),desc=f"three-class {a.method}"):
  student.train(); ls=[]
  for x,y in tqdm(train,leave=False):
   x,y=x.to(dev,non_blocking=True),y.to(dev,non_blocking=True); opt.zero_grad(set_to_none=True); logits=student(x)
   if teacher is None: loss=ce(logits,y)
   else:
    with torch.inference_mode(): tl=teacher(x)
    if a.method=="kd": loss=kd_loss(logits,y,tl,a.alpha,a.temperature)
    elif a.method=="ctkd": loss=ctkd_loss(logits,y,tl,a.alpha)
    elif a.method=="dkd": loss=dkd_loss(logits,tl,y,a.temperature,1.,a.nckd_weight)
    else: raise ValueError(a.method)
   loss.backward(); opt.step(); ls.append(loss.item())
  m=base.evaluate(student,valid,nn.CrossEntropyLoss(),dev); hist.append({"epoch":e,"train_loss":sum(ls)/len(ls),"val_loss":m["loss"],"val_accuracy":m["accuracy"],"lr":opt.param_groups[0]["lr"]})
  base.original_three_lr_step(opt,val_losses,m["loss"])
  if m["accuracy"]>best: best,be=float(m["accuracy"]),e; torch.save({"state_dict":student.state_dict(),"args":vars(a),"student_width":student.student_width,"student_attention":student.student_attention},out/"best.pt")
 student.load_state_dict(torch.load(out/"best.pt",map_location=dev,weights_only=False)["state_dict"]); result=base.evaluate(student,test,nn.CrossEntropyLoss(),dev); result.update({"method":a.method,"task":"three-class","seed":a.seed,"split_protocol":a.split_protocol,"best_epoch":be,"best_val_accuracy":best,"alpha":a.alpha,"temperature":a.temperature,"nckd_weight":a.nckd_weight})
 result['student_width']=student.student_width
 result['student_attention']=student.student_attention
 result['class_weights']=class_weights.tolist() if class_weights is not None else None
 result['train_shuffle']=True
 result['teacher_checkpoint']=str(a.teacher_checkpoint) if a.teacher_checkpoint is not None and teacher is not None else None
 with (out/"history.csv").open("w",newline="",encoding="utf-8") as f: w=csv.DictWriter(f,fieldnames=hist[0].keys());w.writeheader();w.writerows(hist)
 if a.method=="dkd": result["display_name"]="Robust KD"
 with (out/"test_metrics.json").open("w",encoding="utf-8") as f: json.dump(result,f,ensure_ascii=False,indent=2)
 print(f"Completed: {out}")
if __name__=="__main__": main()
