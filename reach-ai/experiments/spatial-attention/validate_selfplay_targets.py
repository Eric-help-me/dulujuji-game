"""Unit-test converter with genuine native game states and *test-only* known
probability/count vectors. Test vectors are never emitted as training data.
Actual production trajectories can be validated from JSON and NPZ with --actual.
"""
import argparse,json,glob,os
import numpy as np
from selfplay_targets import convert_game
from duel import State

def validate(rec,winner,gid):
    d=convert_game(rec,winner,gid);n=len(rec)
    assert np.array_equal(d["spatial"],np.array([r["spatial"] for r in rec]))
    assert np.array_equal(d["policyTargetsNCMove"][:,0],np.array([r["visits"] for r in rec]))
    assert np.array_equal(d["policyTargetsNCMove"][:-1,1],d["policyTargetsNCMove"][1:,0])
    assert d["globalTargetsNC"][-1,28]==0 and np.all(d["globalTargetsNC"][:-1,28]==1)
    terminal=np.eye(3)[{2:0,1:1,0:2}[winner]]
    vals=[np.array(r["root_value"])[[1,0,2]] if r["side"]==1 else np.array(r["root_value"]) for r in rec]+[terminal]
    for i,r in enumerate(rec):
        for off,factor in ((0,0.),(4,1/18.6),(8,1/6.6),(12,1/2.6),(16,1.)):
            # Independent direct formula matches C++ loop, not recurrence.
            target=sum(factor*(1-factor)**(j-i)*vals[j] for j in range(i,n))+((1-factor)**(n-i))*terminal
            if r["side"]==1:target=target[[1,0,2]]
            assert np.allclose(target,d["globalTargetsNC"][i,off:off+3],atol=1e-6)
    assert (d["future_mask"][:,0]>=d["future_mask"][:,1]).all() and (d["future_mask"][:,1]>=d["future_mask"][:,2]).all()
    for k in range(3):assert not d["future"][d["future_mask"][:,k]==0,2*k:2*k+2].any()
    return d

def mock_test():
    rng=np.random.default_rng(27)
    s=State();rec=[]
    while s.winner<0:
        x,g,legal=s.inputs()
        a=int(rng.choice(np.flatnonzero(legal)))
        # deterministic test vector (not for training)
        v=np.zeros(101,np.int16);v[legal]=1
        wd=rng.dirichlet([2.,2.,.01])
        rec.append({"spatial":x,"global":g,"visits":v,"root_value":wd,"side":s.player,"stage":s.stage,"action":a})
        s=s.child(a)
    d=validate(rec,s.winner,"converter-unit-test")
    print("Unit PASS",len(rec),"native states; correct white/black and same-stage TD, policy shifts, masks")
def real_test(globpath):
    for fn in sorted(glob.glob(globpath)):
        o=json.load(open(fn))
        if "records" not in o or not os.path.exists(fn[:-5]+".npz"):continue
        s=State()
        for i,r in enumerate(o["records"]):
            x,g,legal=s.inputs()
            assert np.array_equal(x,r["spatial"]) and np.allclose(g,r["global"])
            assert (s.player,s.stage)==(r["side"],r["stage"])
            counts=np.array(r["visits"])
            assert counts.sum()==o["visits"]-1 and r["root_visits"]==o["visits"]
            assert not (counts[~legal]>0).any() and legal[r["action"]]
            s=s.child(r["action"])
        assert s.winner==o["winner"]
        d=validate(o["records"],o["winner"],o["game_id"])
        with np.load(fn[:-5]+".npz",allow_pickle=False) as actual:
            for k,v in d.items():assert np.allclose(v,actual[k]),(fn,k)
        print("Real PASS",fn,len(o["records"]),d["future_mask"].sum(axis=0).tolist())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--actual");a=p.parse_args()
    mock_test()
    if a.actual:real_test(a.actual)
