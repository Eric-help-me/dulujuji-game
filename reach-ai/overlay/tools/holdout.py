from pathlib import Path
import sys,json
sys.path.insert(0,'python')
import numpy as np
import torch
from load_model import load_model
import modelconfigs
from model_pytorch import Model
data=Path('results/holdout')
items=[]
for p in sorted(data.glob('*.npz')):
 with np.load(p) as tmp:
  items.append({k:tmp[k] for k in tmp.files})
d={k:np.concatenate([a[k] for a in items]) for k in items[0]}
B=torch.tensor(np.unpackbits(d['binaryInputNCHWPacked'],axis=2)[:,:,:100],dtype=torch.float32).reshape(-1,22,10,10)
G=torch.tensor(d['globalInputNC'],dtype=torch.float32)
T=torch.tensor(d['globalTargetsNC'],dtype=torch.float32)
P=torch.tensor(d['policyTargetsNCMove'][:,0,:],dtype=torch.float32)
P=P/P.sum(1,keepdim=True)
F=torch.tensor(d['valueTargetsNCHW'][:,2:4,:,:],dtype=torch.float32)
torch.manual_seed(314)  # Reference initialization only, not the actual pre-training checkpoint.
with torch.no_grad():
 for file in ['init']+sys.argv[1:]:
  if file=='init':
   net=Model(modelconfigs.config_of_name['b4c32'],10)
   net.initialize()
   step=0
  else:
   raw,swa,state=load_model(file,True,'cpu',pos_len=10)
   net=swa.module
   step=state['train_state']['global_step_samples']
  net.eval()
  outs=[net(b,g)[0] for b,g in zip(B.split(64),G.split(64))]
  f=torch.cat([o[6] for o in outs]).tanh()
  val=torch.cat([o[1] for o in outs]).log_softmax(1)
  logits=torch.cat([o[0] for o in outs])[:,0,:].log_softmax(1)
  assert torch.isfinite(logits).all() and torch.isfinite(val).all() and torch.isfinite(f).all()
  y=T[:,33]>0
  mse=(f[y]-F[y]).square().mean(dim=(0,2,3))
  print(json.dumps(dict(samples=step,positions=len(T),games=len(torch.unique(T[:,41:47],dim=0)),value_cross_entropy=float(-(T[:,:3]*val).sum(1).mean()),policy_cross_entropy=float(-(P*logits).sum(1).mean()),future_mse=mse.tolist(),future_valid_rows=int(y.sum()))),flush=True)
