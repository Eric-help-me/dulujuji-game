"""Actual search trajectory -> original training schema + spatial supervision.
Training data must supply real per-root visits and WDL estimates, native
states, actual winner and actions. No synthetic/unobserved TD targets.
"""
import hashlib
import numpy as np
from spatial_features import spatial_features

def _hash_parts(game_id):
    if isinstance(game_id,str) and len(game_id)==32:
        try: b=int(game_id,16)
        except ValueError: b=int.from_bytes(hashlib.sha256(game_id.encode()).digest()[:16],"big")
    else:b=int.from_bytes(hashlib.sha256(str(game_id).encode()).digest()[:16],"big")
    low=b&((1<<64)-1);high=b>>64
    parts=lambda v: [v&0x3fffff,(v>>22)&0x3fffff,(v>>44)&0xfffff]
    return parts(low)+parts(high)

def _entropy(probs):
    p=probs[probs>0]
    return -float((p*np.log(p)).sum())

def convert_game(records,winner,game_id):
    """Convert complete native trajectory into aligned NumPy tensors.
    records: dicts spatial (22,10,10), global (19,), visits (101 integer),
       root_value (W/L/NR probabilities relative to side), side (1=B,2=W),
       stage (0=move,1=wall), action (0..100), optional nn_prior, root_visits.
    winner: absolute 1=B,2=W,0=no result. Pass must be final, no ordinary
       action continuation after it. Invalid/unavailable auxiliary labels masked.
    """
    if winner not in (0,1,2) or not records:raise ValueError("complete winner and nonempty history required")
    n=len(records)
    x=np.stack([r["spatial"] for r in records]); g=np.stack([r["global"] for r in records]).astype(np.float32)
    if x.shape!=(n,22,10,10) or g.shape!=(n,19) or not np.isin(x,[0,1]).all() or not np.isfinite(g).all():
        raise ValueError("invalid native input")
    x=x.astype(np.uint8);extra=spatial_features(x)
    visits=np.stack([r["visits"] for r in records])
    wdls=np.stack([r["root_value"] for r in records]).astype(np.float64)
    sides=np.array([r["side"] for r in records]);stages=np.array([r["stage"] for r in records]);actions=np.array([r["action"] for r in records])
    if (visits.shape!=(n,101) or not (visits==visits.astype(np.int64)).all() or visits.min()<0 or visits.max()>32767 or (visits.sum(axis=1)==0).any()
       or wdls.shape!=(n,3) or not np.isfinite(wdls).all() or wdls.min()<-1e-7 or not np.allclose(wdls.sum(axis=1),1,atol=1e-5)
       or not np.isin(sides,[1,2]).all() or not np.isin(stages,[0,1]).all()
       or not np.array_equal(stages,g[:,0]) or not ((0<=actions)&(actions<=100)).all()):
        raise ValueError("invalid search visits/value/phase/side")
    # Validate entire trajectory without engine dependency: next board exactly
    # equals applied move+wall and perspective switch, and current legal sets
    # match the engine's phase. PASS can only end the game.
    if sides[0]!=1 or stages[0]!=0:raise ValueError("full game must start black movement")
    passes=np.flatnonzero(actions==100)
    if len(passes) and (len(passes)!=1 or passes[0]!=n-1 or winner!=3-sides[-1]):
        raise ValueError("pass/terminal mismatch")
    for i in range(n):
        stage=stages[i]; own=x[i,1];opp=x[i,2];wall=x[i,3]
        if stage==0:
            if not np.array_equal(extra[i,0],x[i,4]):raise ValueError("native movement map disagrees")
            regular=extra[i,0].reshape(100).astype(bool)
        else:regular=(x[i,0].astype(bool)&~(own|opp|wall).astype(bool)).reshape(100)
        legal=np.r_[regular,not regular.any()]
        if not legal[actions[i]] or visits[i,actions[i]]<=0 or (visits[i,~legal]>0).any():
            raise ValueError("search contains illegal or unvisited action")
        if i+1<n:
            board=x[i,:4].copy()
            if stage==0:
                board[1]=0;board[1].flat[actions[i]]=1; expect_side=sides[i];expect_stage=1
            else:
                board[3].flat[actions[i]]=1;board[[1,2]]=board[[2,1]];expect_side=3-sides[i];expect_stage=0
            if not np.array_equal(board,x[i+1,:4]) or sides[i+1]!=expect_side or stages[i+1]!=expect_stage:
                raise ValueError("invalid trajectory state transition")
    wdls=np.maximum(wdls,0.);wdls/=wdls.sum(axis=1,keepdims=True)
    white=wdls.copy();white[sides==1]=white[sides==1][:,[1,0,2]]
    terminal=np.zeros(3,np.float64);terminal[{2:0,1:1,0:2}[winner]]=1.
    white=np.vstack([white,terminal])
    tg=np.zeros((n,64),np.float32)
    # Exact original C++ fillValueTDTargets: exponential mixture from each row
    # including terminal tail mass. The factors match 10x10 board area.
    # 0 terminal only; 1 actual root WDL. Keeping white frame through
    # backward recurrence avoids sign errors on same-player move+wall.
    for offset,factor in ((0,0.),(4,1/(1+100*.176)),(8,1/(1+100*.056)),(12,1/(1+100*.016)),(16,1.)):
        v=terminal.copy()
        for i in range(n-1,-1,-1):
            v=(1-factor)*v+factor*white[i]
            tg[i,offset:offset+3]=v if sides[i]==2 else v[[1,0,2]]
    # Original expected time of arrival of W/L variance, metadata.
    d=np.diff(white[:,0]-white[:,1])**2
    for i in range(n):tg[i,22]=(np.arange(1,n-i+1)*d[i:]).sum()
    tg[:,25]=1;tg[:,26]=1;tg[:-1,28]=1
    # Original policy[1] is next SUBACTION regardless of same/opponent side.
    # Last row's missing next policy uses original uniform placeholder with mask0.
    policy=np.ones((n,2,101),np.int16);policy[:,0]=visits.astype(np.int16);policy[:-1,1]=visits[1:].astype(np.int16)
    value=np.zeros((n,5,10,10),np.int8);future=np.zeros((n,6,10,10),np.uint8);masks=np.zeros((n,3),np.float32)
    for i,r in enumerate(records):
        stage=stages[i];side=sides[i];k=i+(2 if stage==0 else 1);q=k+2
        # Old C++ target: opponent turn directly after own wall, then own
        # turn after opponent's reply. Pre-pass board can be used because it
        # is a complete wall boundary. No label after terminal pass.
        if q<n and stages[k]==stages[q]==0 and sides[k]==3-side and sides[q]==side:
            value[i,2]=extra[k,0];value[i,3]=extra[q,0];tg[i,33]=.1
        for j,h in enumerate((1,3,5)):
            q=i+4*h-stage
            if q<n and stages[q]==0 and sides[q]==side and actions[q]!=100 and extra[q,0].any():
                future[i,2*j:2*j+2]=extra[q,:2];masks[i,j]=1
        p=visits[i]/visits[i].sum()
        tg[i,32]=_entropy(p)
        if "nn_prior" in r:
            prior=np.asarray(r["nn_prior"],np.float64)
            if prior.shape!=(101,) or prior.min()<0 or not np.isclose(prior.sum(),1,atol=1e-5):
                raise ValueError("invalid NN prior")
            tg[i,30]=max(0.,float((p[p>0]*np.log(p[p>0]/np.maximum(prior[p>0],1e-100))).sum()))
            tg[i,31]=tg[i,59]=_entropy(prior)
        for col,key in ((30,"policy_surprise"),(31,"policy_entropy"),(32,"search_entropy")):
            if key in r:tg[i,col]=float(r[key])
        if "nn_value" in r:
            v=np.asarray(r["nn_value"]);tg[i,57]=v[0]-v[1]
        tg[i,60]=int(r.get("root_visits",visits[i].sum()+1))
    tg[:,36:41]=1 # no randomized history dropping on these rows
    tg[:,41:47]=_hash_parts(game_id);tg[:,51]=np.arange(n);tg[:,63]=1
    packed=np.packbits(x.reshape(n,22,100),axis=2)
    return dict(spatial=x,extra=extra,future=future,future_mask=masks,
           binaryInputNCHWPacked=packed,globalInputNC=g,policyTargetsNCMove=policy,
           globalTargetsNC=tg,valueTargetsNCHW=value,scoreDistrN=np.zeros((n,320),np.int8),
           **{"global":g})
