"""Three-class TA: attention CNN teacher -> grayscale ResNet-18 -> original student."""
from __future__ import annotations
import argparse,csv,json,os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="1"
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import train_label_smoothing as base
from teacher_h5 import three_class_teacher

class GrayResNet18(base.ResNet18Student):
 def __init__(self):
  nn.Module.__init__(self); self.stem=nn.Sequential(nn.Conv2d(1,64,7,2,3,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d(3,2,1)); self.in_channels=64; self.layer1=self._layer(64,2);self.layer2=self._layer(128,2,2);self.layer3=self._layer(256,2,2);self.layer4=self._layer(512,2,2);self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.4),nn.Linear(512,3))

def kd(s,y,t,a,temp): return a*F.cross_entropy(s,y)+(1-a)*F.kl_div(F.log_softmax(s/temp,1),F.softmax(t/temp,1),reduction='batchmean')*temp**2
def fit(model,teacher,train,valid,dev,args,title,ckpt):
 opt=torch.optim.Adam(model.parameters(),lr=args.learning_rate,eps=1e-7); ce=nn.CrossEntropyLoss(); best,be,h=-1.,0,[]; val_losses=[]
 for e in tqdm(range(1,args.epochs+1),desc=title):
  model.train(); ls=[]
  for x,y in tqdm(train,leave=False):
   x,y=x.to(dev,non_blocking=True),y.to(dev,non_blocking=True);opt.zero_grad(set_to_none=True)
   with torch.inference_mode(): tl=teacher(x)
   v=kd(model(x),y,tl,args.alpha,args.temperature);v.backward();opt.step();ls.append(v.item())
  m=base.evaluate(model,valid,ce,dev);h.append({'epoch':e,'train_loss':sum(ls)/len(ls),'val_loss':m['loss'],'val_accuracy':m['accuracy'],'lr':opt.param_groups[0]['lr']})
  base.original_three_lr_step(opt,val_losses,m['loss'])
  if m['accuracy']>best: best,be=float(m['accuracy']),e;torch.save({'state_dict':model.state_dict(),'args':vars(args),'student_width':getattr(model,'student_width',None),'student_attention':getattr(model,'student_attention',None)},ckpt)
 model.load_state_dict(torch.load(ckpt,map_location=dev,weights_only=False)['state_dict']);return be,best,h
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True, choices=(62, 72, 82));p.add_argument('--split-seed',type=int,default=42);p.add_argument('--split-protocol',choices=['tf-reproduction','patient-disjoint'],default='tf-reproduction');p.add_argument('--epochs',type=int,default=100);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--workers',type=int,default=2);p.add_argument('--learning-rate',type=float,default=1e-4);p.add_argument('--alpha',type=float,default=.5);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--output',type=Path,default=Path('results'));p.add_argument('--teacher-checkpoint',type=Path); a=p.parse_args()
 base.seed_everything(a.seed);tr,va,te=base.three_class_splits(a.split_seed,a.split_protocol);opts=dict(batch_size=a.batch_size,num_workers=a.workers,pin_memory=True)
 if a.teacher_checkpoint: __import__('teacher_h5').validate_teacher_split(a.teacher_checkpoint,(tr,va,te))
 if a.workers:opts.update(persistent_workers=True,prefetch_factor=2)
 train=DataLoader(base.ThreeClassMatDataset(tr),shuffle=True,drop_last=True,**opts);valid=DataLoader(base.ThreeClassMatDataset(va),shuffle=False,drop_last=True,**opts);test=DataLoader(base.ThreeClassMatDataset(te),shuffle=False,**opts);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 if dev.type!='cuda':raise RuntimeError('CUDA is required.')
 out=base.create_run_directory(a.output/'tf_matched'/'three-class'/'takd'/f'seed_{a.seed}');teacher,tp=three_class_teacher(a.teacher_checkpoint);teacher=teacher.to(dev);assistant=GrayResNet18();assistant.apply(base.initialize_like_keras);assistant=assistant.to(dev);print(f'Using {torch.cuda.get_device_name(0)}; saving: {out}')
 ae,av,ah=fit(assistant,teacher,train,valid,dev,a,'teacher -> assistant',out/'assistant_best.pt');student=base.ThreeClassStudent();student.apply(base.initialize_like_keras);student=student.to(dev);se,sv,sh=fit(student,assistant,train,valid,dev,a,'assistant -> student',out/'best.pt');result=base.evaluate(student,test,nn.CrossEntropyLoss(),dev);result.update({'method':'takd','task':'three-class','seed':a.seed,'split_protocol':a.split_protocol,'best_epoch':se,'best_val_accuracy':sv,'assistant_best_epoch':ae,'assistant_best_val_accuracy':av,'teacher_checkpoint':str(tp),'alpha':a.alpha,'temperature':a.temperature,'train_shuffle':True})
 result['student_width']=student.student_width
 result['student_attention']=student.student_attention
 for name,h in (('assistant_history.csv',ah),('history.csv',sh)):
  with (out/name).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=h[0].keys());w.writeheader();w.writerows(h)
 with (out/'test_metrics.json').open('w',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
 print(f'Completed: {out}')
if __name__=='__main__':main()
