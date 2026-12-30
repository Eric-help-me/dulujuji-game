"""Candidate self-play with real original rule engine, actual 100 PUCT visits.
Search leaf WDL is accumulated in white perspective and converted to current side.
Each root uses Dirichlet exploration + visit-temperature sampling, matching the
original configuration's total concentration, noise weight, and temperature schedule.
Artifacts: one atomic trajectory JSON and training NPZ per finished game.
"""
import argparse,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
from duel import State,Evaluator
from fast_spatial import spatial_features

class WDLNode:
    def __init__(self,state):
        self.state=state;self.actions=None;self.children={}
        self.n=0;self.sum_white=np.zeros(3,np.float64)
    def playout(self,net,root_rng=None):
        s=self.state
        w=s.winner
        if w>=0:
            v=np.eye(3,dtype=np.float64)[0 if w==2 else 1 if w==1 else 2]
        elif self.actions is None:
            x,g,legal=s.inputs()
            logits,value=net(x,g)
            self.actions=np.flatnonzero(legal)
            z=logits[self.actions];z=np.exp(z-z.max());self.nn_prior=z/z.sum()
            self.prior=self.nn_prior.copy()
            if root_rng is not None and len(self.prior)>1:
                alpha=10.83/len(self.prior)
                self.prior=(0.75*self.prior+0.25*root_rng.dirichlet(np.full(len(self.prior),alpha))).astype(np.float32)
            self.visits=np.zeros(len(self.actions),np.int32)
            self.sums=np.zeros(len(self.actions),np.float64)
            v=np.exp(value-value.max());v=(v/v.sum()).astype(np.float64)
            self.nn_value=v.copy().astype(np.float32)
            if s.player==1:v=v[[1,0,2]]
        else:
            q=np.divide(self.sums,self.visits,out=np.zeros_like(self.sums),where=self.visits>0)
            q*=1 if s.player==2 else -1
            u=1.25*self.prior*math.sqrt(max(self.n,1))/(1+self.visits)
            j=int(np.argmax(q+u))
            if j not in self.children:self.children[j]=WDLNode(s.child(self.actions[j]))
            v=self.children[j].playout(net)
            self.visits[j]+=1;self.sums[j]+=v[0]-v[1]
        self.n+=1;self.sum_white+=v
        return v
    def search(self,net,rng,ply,visits):
        for i in range(visits):self.playout(net,rng if i==0 else None)
        assert self.n==visits and self.visits.sum()==visits-1
        temperature=0.15+(0.75-0.15)*2**(-ply/12.)
        nz=self.visits>0
        probs=np.zeros_like(self.prior)
        logw=np.log(self.visits[nz])/temperature
        probs[nz]=np.exp(logw-logw.max());probs/=probs.sum()
        a=int(rng.choice(self.actions,p=probs))
        visits_full=np.zeros(101,np.int32);visits_full[self.actions]=self.visits
        prior_full=np.zeros(101,np.float32);prior_full[self.actions]=self.prior
        nn_full=np.zeros(101,np.float32);nn_full[self.actions]=self.nn_prior
        v=(self.sum_white/self.n).astype(np.float32)
        if self.state.player==1:v=v[[1,0,2]]
        assert abs(v.sum()-1)<1e-5 and (visits_full>=0).all() and visits_full[a]>0
        target=self.visits/self.visits.sum()
        kl=float(np.sum(target[nz]*(np.log(target[nz])-np.log(np.maximum(self.nn_prior[nz],1e-30)))))
        nnz=self.nn_prior>0
        entropy=float(-np.sum(self.nn_prior[nnz]*np.log(self.nn_prior[nnz])))
        search_entropy=float(-np.sum(target[nz]*np.log(target[nz])))
        return {'visits':visits_full,'root_prior':prior_full,'nn_prior':nn_full,
                'root_value':v,'nn_value':self.nn_value,'side':self.state.player,'stage':self.state.stage,'action':a,
                'policy_surprise':kl,'policy_entropy':entropy,'search_entropy':search_entropy,
                'root_visits':self.n}
def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False))
    os.replace(tmp,path)
def convert_list(record):
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in record.items()}

def generate(net,rng,args,gid):
    s=State();records=[];t=time.time();calls=net.calls
    while s.winner<0:
        x,g,legal=s.inputs()
        rec=WDLNode(s).search(net,rng,len(records),args.visits)
        assert not np.any(rec['visits'][~legal]) and legal[rec['action']]
        rec.update(spatial=x.astype(np.uint8),global_=g)
        rec['global']=rec.pop('global_')
        records.append(rec);s=s.child(rec['action'])
        assert len(records)<=199
    return records,s.winner,net.calls-calls,time.time()-t
def main():
    import torch
    from selfplay_targets import convert_game
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=Path('candidate-inference-portable.pt2'))
    p.add_argument('--out',type=Path,default=Path('selfplay-s1-100'))
    p.add_argument('--games',type=int,default=16)
    p.add_argument('--visits',type=int,default=100)
    p.add_argument('--seed',type=int,default=9912701)
    p.add_argument('--start',type=int,default=0)
    a=p.parse_args()
    if a.visits<2:raise ValueError('at least 2 visits')
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert a.model.suffix=='.pt2','Only local Torch graph backend allowed'
    model_sha=hashlib.sha256(a.model.read_bytes()).hexdigest()
    net=Evaluator(a.model,spatial_features)
    s=State();x,g,_=s.inputs();net(x,g)
    for i in range(a.start,a.start+a.games):
        dest=a.out/f'game-{i:05d}'
        jpath=dest.with_suffix('.json');npath=dest.with_suffix('.npz')
        metadata_path=dest.with_suffix('.meta.json')
        gid=hashlib.sha256(f'{model_sha}:{a.seed}:{i}'.encode()).hexdigest()[:32].upper()
        expected={'game_id':gid,'model_sha256':model_sha,'seed':a.seed,'index':i,'visits':a.visits}
        if jpath.exists():
            traj=json.loads(jpath.read_text())
            if any(traj.get(k)!=v for k,v in expected.items()):raise ValueError(f'Incompatible resume {dest}')
            records=traj['records'];winner=traj['winner']
        elif npath.exists() or metadata_path.exists():
            raise ValueError(f'Cannot safely recover missing trajectory {dest}')
        else:
            rng=np.random.default_rng(np.random.SeedSequence([a.seed,i]))
            records,winner,calls,elapsed=generate(net,rng,a,i)
            traj={**expected,'winner':winner,'nn_calls':calls,'seconds':elapsed,
                  'records':[convert_list(r) for r in records]}
            atomic_json(jpath,traj)
        data=convert_game(records,winner,gid)
        if npath.exists():
            with np.load(npath,allow_pickle=False) as old:
                if set(old.files)!=set(data) or not all(np.array_equal(old[k],data[k]) for k in data):
                    raise ValueError(f'Existing NPZ differs from trajectory {dest}')
        else:
            tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);os.replace(tmp,npath)
        meta={k:traj[k] for k in ('game_id','model_sha256','seed','index','winner','visits','nn_calls','seconds')}
        meta['rows']=len(records)
        if metadata_path.exists():
            if json.loads(metadata_path.read_text())!=meta:raise ValueError(f'Existing meta differs {dest}')
        else:atomic_json(metadata_path,meta)
        print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
