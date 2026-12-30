import argparse,json,time,hashlib,copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from candidate_model import Candidate,Inference,load_baseline,load_candidate
from metrics_pytorch import Metrics
torch.set_num_threads(2)
torch.manual_seed(72)
rng=np.random.default_rng(72)
p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=2);p.add_argument('--resume');p.add_argument('--fresh',action='append',default=[]);p.add_argument('--fresh-repeat',type=int,default=4);p.add_argument('--output-prefix',default='candidate');a=p.parse_args()
basepath='reach-live/live/R00072/train/checkpoint.ckpt'
b=load_baseline(basepath).eval()
m=load_candidate(a.resume) if a.resume else Candidate(copy.deepcopy(b))
# train base + additional residual parameters at distinct rates; inherited momentum reset intentionally.
opt=torch.optim.AdamW([{'params':m.base.parameters(),'lr':0.0002},{'params':[v for k,v in m.named_parameters() if not k.startswith('base.')],'lr':0.001}],weight_decay=1e-5)
if a.resume:
 d=torch.load(a.resume,map_location='cpu',weights_only=False);opt.load_state_dict(d['optimizer'])
files=sorted(Path('relabeled').glob('batch-*.npz'))
freshfiles=[f for path in a.fresh for f in sorted(Path(path).glob('*.npz')) if not f.name.endswith('.tmp.npz')]
files+=freshfiles
fresh_flags=[]
keys=['spatial','global','extra','future','future_mask','policyTargetsNCMove','globalTargetsNC','scoreDistrN','valueTargetsNCHW']
raw={k:[] for k in keys}
for path in files:
 with np.load(path) as z:
  for k in keys:raw[k].append(z[k])
  fresh_flags.extend([path in freshfiles]*len(raw['spatial'][-1]))
data={k:torch.from_numpy(np.concatenate(v)).float() for k,v in raw.items()}
hashes=data['globalTargetsNC'][:,41:47].numpy().astype('int64')
hold=np.array([int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:4],'little')%10==0 for row in hashes])
trainids=np.flatnonzero(~hold);val=np.flatnonzero(hold)
assert len(trainids)>0 and len(val)>0
assert not (set(map(tuple,hashes[trainids])) & set(map(tuple,hashes[val])))
fresh_flags=np.array(fresh_flags,dtype=bool)
fresh_train=trainids[fresh_flags[trainids]]
if len(fresh_train):trainids=np.concatenate([trainids]+[fresh_train]*max(0,a.fresh_repeat-1))
print('split train incl repeat',len(trainids),'holdout',len(val),'fresh distinct training',len(fresh_train),flush=True)
def loss(raw,f,idx,model,train):
 t={k:v[idx] for k,v in data.items()}
 batch={k:t[k] for k in ('policyTargetsNCMove','globalTargetsNC','scoreDistrN','valueTargetsNCHW')}
 batch.update(binaryInputNCHW=t['spatial'],globalInputNC=t['global'])
 met=Metrics(len(idx),1,model)
 d=met.metrics_dict_batchwise(model,model.postprocess_output((raw,)),batch,is_training=train,soft_policy_weight_scale=1.,value_loss_scale=1.,td_value_loss_scales=[.4583,.4583,.125],main_loss_scale=None,intermediate_loss_scale=None,intermediate_distill_scale=None)
 w=t['future_mask'].repeat_interleave(2,dim=1)[:,:,None,None]*t['spatial'][:,0:1]
 if f is not None:
  aux=(F.binary_cross_entropy_with_logits(f,t['future'],reduction='none')*w).sum()/w.sum().clamp_min(1)
 else:aux=torch.zeros(())
 old=d['loss_sum']/len(idx)
 return old+0.5*aux,torch.stack([d['p0loss_sum']/len(idx),d['vloss_sum']/len(idx),d['fploss_sum']/len(idx),aux,old]).detach()
def evalmodel(model,new):
 model.eval();out=[]
 with torch.no_grad():
  for i in range(0,len(val),64):
   idx=val[i:i+64]
   s,g,e=(data[k][idx] for k in ['spatial','global','extra'])
   h,f=model(s,g,e) if new else (model(s,g)[0],None)
   _,met=loss(h,f,idx,model.base if new else model,False)
   out.append(met.numpy()*len(idx))
 return (np.sum(out,axis=0)/len(val)).tolist()
history={'keys':['policy','value','old_future','new_future','original_loss'],'train_rows':len(trainids),'holdout_rows':len(val),'fresh_unique_train_rows':len(fresh_train),'fresh_total_rows':int(fresh_flags.sum()),'fresh_repeat':a.fresh_repeat,'baseline':evalmodel(b,False),'initial':evalmodel(m,True),'epochs':[]}
print(history,flush=True)
start_epoch=0
if a.resume:
 history['prior_metrics']=d.get('metrics',{});start_epoch=d.get('epoch',0)
 for _ in range(start_epoch):rng.permutation(trainids)
for epoch in range(start_epoch,start_epoch+a.epochs):
 m.train();start=time.time()
 for i in range(0,len(trainids),64):
  idx=order[i:i+64] if i else (order:=rng.permutation(trainids))[:64]
  s,g,e=(data[k][idx] for k in ['spatial','global','extra'])
  h,f=m(s,g,e)
  l,met=loss(h,f,idx,m.base,True)
  assert torch.isfinite(l)
  opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
  if i%2048==0:print('epoch',epoch,'rows',i,'loss',float(l),flush=True)
 v=evalmodel(m,True);history['epochs'].append({'epoch':epoch+1,'holdout':v,'seconds':time.time()-start})
 print(history['epochs'][-1],flush=True)
 torch.save({'config':b.config,'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'source':'R72 SWA','metrics':history},a.output_prefix+'.ckpt.tmp')
 Path(a.output_prefix+'.ckpt.tmp').replace(a.output_prefix+'.ckpt')
 Path(a.output_prefix+'-metrics.json').write_text(json.dumps(history,indent=2))
s,g,e=(data[k][:1].clone().contiguous() for k in ['spatial','global','extra'])
m.eval()
graph=torch.export.export(Inference(m).eval(),(s,g,e))
torch.export.save(graph,a.output_prefix+'-inference.pt2')
with torch.no_grad():
 y=Inference(m)(s,g,e); yy=graph.module()(s,g,e)
 print('export diff',[float((i-j).abs().max()) for i,j in zip(y,yy)],flush=True)
