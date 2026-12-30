"""Compare original .bin.gz native GTP and graph outputs under identical rules."""
from duel import *
import subprocess,re,sys
from spatial_features import spatial_features
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
net=Evaluator(HERE/'baseline-inference.pt2',spatial_features)
rng=np.random.default_rng(73)
report=[]
s=State()
cmd=[]
for k in range(12):
    x,g,l=s.inputs()
    p,v=net(x,g)
    p=np.exp(np.where(l,p,-1e9)-np.max(p[l]));p=p/p.sum()
    v=np.exp(v-np.max(v));v/=v.sum()
    if s.player==1:v=v[[1,0,2]]
    out=subprocess.run([str(HERE/'arena-katago'),'gtp','-config','reach-live/gtp.cfg','-model','reach-live/live/R00072/model/model.bin.gz'],input='\n'.join(cmd+['kata-raw-nn 0','quit'])+'\n',text=True,capture_output=True,check=True)
    assert '?' not in out.stdout, out.stdout
    rows=re.search(r'\npolicy\n(.+?)\npolicyPass\s+(\S+)',out.stdout,re.S)
    assert rows
    raw=np.array([float(t) for t in rows[1].split()+[rows[2]]],dtype=np.float32)
    assert np.array_equal(np.isfinite(raw),l)
    rawv=np.array([float(re.search(r'\n'+lab+r'\s+(\S+)',out.stdout)[1]) for lab in ['whiteWin','whiteLoss','noResult']])
    row={'ply':k,'side':s.player,'stage':s.stage,'legal_count':int(l.sum()),'policy_max_error':float(np.max(abs(raw[l]-p[l]))),'value_max_error':float(np.max(abs(rawv-v)))}
    assert max(row['policy_max_error'],row['value_max_error'])<3e-6,row
    report.append(row); print(row,flush=True)
    a=int(rng.choice(np.flatnonzero(l)));x,y=a%10,a//10
    cmd.append(f'play {"B" if s.player==1 else "W"} {"pass" if a==100 else "ABCDEFGHJK"[x]+str(10-y)}')
    s=s.child(a)
    if s.winner>=0:break
(HERE/'baseline-parity.json').write_text(json.dumps(report,indent=2))
