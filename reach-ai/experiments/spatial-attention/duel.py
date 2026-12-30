"""Actual PUCT using original C++ game rules and v7 NN inputs for both models."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
import ctypes as c
import argparse, json, math, time
import numpy as np

HERE=Path(__file__).resolve().parent
lib=c.CDLL(str(HERE/'libnative_board.so'))
for fn,r,args in [
    ('dj_new',c.c_void_p,[]),('dj_delete',None,[c.c_void_p]),
    ('dj_player',c.c_int,[c.c_void_p]),('dj_stage',c.c_int,[c.c_void_p]),
    ('dj_winner',c.c_int,[c.c_void_p]),('dj_child',c.c_void_p,[c.c_void_p,c.c_int]),
    ('dj_input',c.c_int,[c.c_void_p,c.c_void_p,c.c_void_p,c.c_void_p])]:
    f=getattr(lib,fn); f.restype=r; f.argtypes=args

class State:
    def __init__(self,ptr=None): self.ptr=lib.dj_new() if ptr is None else ptr
    def __del__(self):
        if getattr(self,'ptr',None): lib.dj_delete(self.ptr); self.ptr=None
    @property
    def player(self): return lib.dj_player(self.ptr)  # 1 black,2 white
    @property
    def stage(self): return lib.dj_stage(self.ptr)
    @property
    def winner(self): return lib.dj_winner(self.ptr)  # -1 ongoing,0 draw
    def child(self,action):
        p=lib.dj_child(self.ptr,int(action))
        if not p: raise ValueError(f'Illegal action {action}')
        return State(p)
    def inputs(self):
        x=np.empty((22,10,10),np.float32); g=np.empty((19,),np.float32); legal=np.empty((101,),np.uint8)
        if not lib.dj_input(self.ptr,x.ctypes.data,g.ctypes.data,legal.ctypes.data):
            raise ValueError('terminal state')
        return x,g,legal.astype(bool)

class Node:
    def __init__(self,state):
        self.state=state
        self.actions=None
        self.children={}
        self.n=0
        self.sum_white=0.
    def evaluate(self,eval_net):
        s=self.state
        if s.winner>=0:
            return 1. if s.winner==2 else (-1. if s.winner==1 else 0.)
        if self.actions is not None: raise RuntimeError('already evaluated')
        x,g,legal=s.inputs()
        logits,value=eval_net(x,g)
        self.actions=np.flatnonzero(legal)
        z=logits[self.actions]; z=np.exp(z-np.max(z)); self.prior=z/z.sum()
        self.visits=np.zeros(len(self.actions),dtype=np.int32)
        self.sums=np.zeros(len(self.actions),dtype=np.float64)
        v=np.exp(value-np.max(value)); v=v/v.sum()
        # Value head [win,loss,noresult] from current player viewpoint.
        return float(v[0]-v[1])*(1 if s.player==2 else -1)
    def playout(self,eval_net,cpuct=1.25):
        if self.actions is None:
            v=self.evaluate(eval_net)
        else:
            q=np.divide(self.sums,self.visits,out=np.zeros_like(self.sums),where=self.visits!=0)
            # Value is always stored in white perspective. Same player move+wall
            # must not invert preference until side actually changes.
            q=q*(1 if self.state.player==2 else -1)
            u=cpuct*self.prior*math.sqrt(max(self.n,1))/(1+self.visits)
            idx=int(np.argmax(q+u))
            if idx not in self.children:
                self.children[idx]=Node(self.state.child(self.actions[idx]))
            v=self.children[idx].playout(eval_net,cpuct)
            self.visits[idx]+=1; self.sums[idx]+=v
        self.n+=1; self.sum_white+=v
        return v
    def search(self,eval_net,visits=None,seconds=None):
        if (visits is None)==(seconds is None): raise ValueError('Specify one budget')
        start=time.perf_counter()
        cap=visits if visits else 10000000
        for i in range(cap):
            if i>=2 and seconds is not None and time.perf_counter()-start>=seconds: break
            self.playout(eval_net)
        if self.visits.sum()==0:
            idx=int(np.argmax(self.prior))
        else:
            idx=int(np.argmax(self.visits))
        return int(self.actions[idx]),self.n,time.perf_counter()-start
    def report(self):
        share=self.visits/max(1,self.visits.sum())
        q=np.divide(self.sums,self.visits,out=np.full_like(self.sums,np.nan),where=self.visits>0)
        own=q*(1 if self.state.player==2 else -1)
        # Utility -> score estimate, NOT pure win rate when no-result probability > 0.
        return [{'action':int(a),'visits':int(n),'visit_share':float(p),'expected_score':None if np.isnan(v) else float((1+v)/2)}
                 for a,n,p,v in zip(self.actions,self.visits,share,own)]

class Evaluator:
    def __init__(self,path,feature_fn=None):
        import torch
        self.torch=torch
        if not str(path).endswith('.pt2'):raise ValueError('Only pure local Torch PT2 backend is enabled')
        self.model=torch.export.load(str(path)).module()
        self.feature_fn=feature_fn
        self.calls=0
    def __call__(self,x,g):
        t=self.torch
        e=self.feature_fn(x[None]).astype(np.float32) if self.feature_fn else np.zeros((1,8,10,10),np.float32)
        with t.inference_mode():
            pl,v,_=self.model(t.from_numpy(x[None]),t.from_numpy(g[None]),t.from_numpy(e))
        pl=pl.numpy();v=v.numpy()
        self.calls+=1
        return pl[0],v[0]

def game(black,white,visits=None,seconds=None,opening=()):
    s=State()
    moves=[]
    for a in opening:
        s=s.child(a);moves.append(int(a))
    stats={1:{'seconds':0.,'cpu_seconds':0.,'visits':0,'actions':0,'eval_calls':0,'forced':0},2:{'seconds':0.,'cpu_seconds':0.,'visits':0,'actions':0,'eval_calls':0,'forced':0}}
    while s.winner<0:
        side=s.player
        model=black if side==1 else white
        node=Node(s)
        cpu_start=time.process_time()
        before=model.calls
        _,_,legal=s.inputs()
        if legal.sum()==1:
            action=int(np.flatnonzero(legal)[0]);n=0;elapsed=0.
            stats[side]['forced']+=1
        else:action,n,elapsed=node.search(model,visits,seconds)
        stats[side]['eval_calls']+=model.calls-before
        stats[side]['cpu_seconds']+=time.process_time()-cpu_start
        stats[side]['seconds']+=elapsed
        stats[side]['visits']+=n
        stats[side]['actions']+=1
        moves.append(action)
        s=s.child(action)
        if len(moves)>199: raise AssertionError('More actions than legal wall-placement bound')
    return {'winner':s.winner,'moves':moves,'stats':stats}

def check():
    s=State()
    x,g,l=s.inputs()
    assert s.player==1 and s.stage==0 and x.shape==(22,10,10)
    assert l[:100].sum()==x[4].sum() and not l[100]
    rng=np.random.default_rng(902)
    seen={0:0,1:0}
    for game_idx in range(10):
        s=State()
        n=0
        while s.winner<0:
            old=s.player;stage=s.stage
            x,g,l=s.inputs()
            assert (g[0]==stage) and x[1].sum()==x[2].sum()==1 and not (x[3]*x[1]).any()
            seen[stage]+=1
            if stage==1: assert np.array_equal(l[:100].reshape(10,10),~(x[1:4].sum(0)>0))
            else: assert np.array_equal(x[4].reshape(-1).astype(bool),l[:100])
            a=int(rng.choice(np.flatnonzero(l)))
            ns=s.child(a)
            if a==100: assert ns.winner==3-old
            elif stage==0: assert ns.player==old and ns.stage==1
            else: assert ns.player==3-old and ns.stage==0
            s=ns;n+=1
            assert n<=199
    print(json.dumps({'native_random_games':10,'stage_counts':seen,'status':'passed'}))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--baseline',type=Path)
    ap.add_argument('--candidate',type=Path)
    ap.add_argument('--visits',type=int)
    ap.add_argument('--seconds',type=float)
    ap.add_argument('--pairs',type=int,default=4)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--opening-policy',choices=['random','baseline'],default='random')
    ap.add_argument('--opening-plies',type=int,default=4)
    ap.add_argument('--fast-features',action='store_true')
    ap.add_argument('--baseline-spatial',action='store_true',help='both candidates have extra features')
    args=ap.parse_args()
    if args.check: check(); raise SystemExit
    import torch
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    if args.fast_features:
        from fast_spatial import spatial_features
    else:
        from spatial_features import spatial_features
    baseline=Evaluator(args.baseline,spatial_features if args.baseline_spatial else None);candidate=Evaluator(args.candidate,spatial_features)
    # Warm both; pair randomly seeded opening and its color-swapped repeat.
    s=State();x,g,l=s.inputs();baseline(x,g);candidate(x,g)
    start=time.time();records=[]
    rng=np.random.default_rng(72072)
    for pair in range(args.pairs):
        # openings from actual rules, 2 full turns so equally developed.
        for attempt in range(200):
            s=State();opening=[]
            for k in range(args.opening_plies):
                if s.winner>=0:break
                x,g,l=s.inputs();allowed=np.flatnonzero(l)
                if args.opening_policy=='baseline':
                    logits,_=baseline(x,g)
                    p=np.exp(logits[allowed]-np.max(logits[allowed]));p=p/p.sum()
                else:p=None
                a=int(rng.choice(allowed,p=p));opening.append(a);s=s.child(a)
            if args.opening_policy=='random':break
            if s.winner<0:
                x,g,l=s.inputs();_,v=baseline(x,g);v=np.exp(v-np.max(v));v/=v.sum()
                if l.sum()>=5 and 0.2<(v[0]+v[2]*0.5)<0.8:
                    break
        else:raise RuntimeError('failed to generate balanced opening')
        for side in ((1,2) if pair%2==0 else (2,1)):
            result=game(candidate if side==1 else baseline,candidate if side==2 else baseline,args.visits,args.seconds,opening)
            result.update(pair=pair,candidate_side=side,opening=opening)
            records.append(result)
            print(json.dumps(result),flush=True)
            if args.output:args.output.write_text(json.dumps({'budget':{'visits':args.visits,'seconds':args.seconds},'threads':args.threads,'opening_policy':args.opening_policy,'opening_plies':args.opening_plies,'backend':'local Torch PT2','fast_features':args.fast_features,'baseline_spatial':args.baseline_spatial,'start':start,'elapsed':time.time()-start,'games':records},indent=2))
    wins=sum(r['winner']==r['candidate_side'] for r in records)
    losses=sum(r['winner']==3-r['candidate_side'] for r in records)
    print(json.dumps({'candidate_wins':wins,'candidate_losses':losses,'draws':len(records)-wins-losses,'elapsed':time.time()-start}),flush=True)
