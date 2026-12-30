"""Relabel archived rows by exact SGF gameHash and turnIdx. Never derive inputs
from SGF suffix. All auxiliary labels masked unless historical state matches
the NPZ row, timeline replays legally, and target snapshot is complete.
"""
import argparse, pathlib, re, collections, json
import numpy as np
from spatial_features import ALL, array, bits, feature_masks, position_planes, spatial_features

HEX=re.compile(r"gameHash=([0-9A-F]{32}),")
MOVES=re.compile(r";([BW])\[([a-j]{2}|)\]")
def cell(v): return 1<<((ord(v[1])-97)*10+ord(v[0])-97)
def read_game(line):
    gid=HEX.search(line)[1]
    root=line[0:MOVES.search(line).start()]
    if 'SZ[10]' not in root: raise ValueError("not size10")
    start=int(re.search(r"startTurnIdx=(\d+)",root)[1])
    B=cell(re.search(r"AB\[([a-j]{2})\]",root)[1]); W=cell(re.search(r"AW\[([a-j]{2})\]",root)[1]); wall=0
    if start!=0: raise ValueError("unsupported initial history")
    side,stage="B",0
    states=[]
    for s,m in MOVES.findall(line):
        if s!=side: raise ValueError("wrong side")
        own,opp=(B,W) if side=="B" else (W,B)
        a,b,*_=feature_masks(own,opp,wall)
        states.append((side,stage,own,opp,wall,a,b))
        if not m:
            # First pass is terminal, and neither that position nor later
            # states are valid future targets.
            return gid,(start,states[:-1],states[-1])
        dst=cell(m)
        if stage==0:
            if not dst&a: raise ValueError("illegal move")
            if side=="B": B=dst
            else: W=dst
            stage=1
        else:
            if dst&(B|W|wall): raise ValueError("illegal wall")
            wall|=dst
            stage=0;side="W" if side=="B" else "B"
    return gid,(start,states,None)

def gather_games(paths):
    games={}; skipped=0
    for p in paths:
        for line in p.read_text().splitlines():
            if not line.strip():continue
            try:
                gid,g=read_game(line)
                if gid in games and games[gid]!=g: raise RuntimeError("different timelines share game hash")
                games[gid]=g
            except (IndexError,ValueError,TypeError):
                skipped+=1
    return games,skipped

def hashes(y):
    return ['%016X%016X'%(d+(e<<22)+(f<<44),a+(b<<22)+(c<<44)) for a,b,c,d,e,f in y[:,41:47].astype(np.int64).tolist()]

def relabel(path,games,stats):
    with np.load(path,allow_pickle=False) as d:
        original={k:d[k] for k in d.files}
    g=original["globalTargetsNC"]; glob=original["globalInputNC"]; x=np.unpackbits(original["binaryInputNCHWPacked"],axis=2)[:,:,:100].reshape(-1,22,10,10)
    extra=spatial_features(x)
    n=len(x); future=np.zeros((n,6,10,10),np.uint8); masks=np.zeros((n,3),np.float32)
    for i,gid in enumerate(hashes(g)):
        stats["rows"]+=1
        # Test against C++ legalMap in the input: valid on movement stages only.
        if glob[i,0]==0:
            stats["stage0_rows"]+=1
            if not np.array_equal(extra[i,0],x[i,4]): raise ValueError(f"legal map mismatch {path} {i}")
        game=games.get(gid)
        if game is None: stats["unmatched_hash"]+=1;continue
        start,states,terminal=game; idx=int(g[i,51])-start
        if idx<0 or idx>=len(states): stats["no_timeline"]+=1;continue
        side,stage,own,opp,wall,a,b=states[idx]
        if stage!=int(glob[i,0]) or not np.array_equal(x[i,:4],position_planes(own,opp,wall)):
            stats["unmatched_board"]+=1;continue
        stats["matched"]+=1
        old=original["valueTargetsNCHW"][i,2:4]
        # Independent check against original two short target legal maps,
        # at opponent turn and our next turn respectively.
        short1=idx+(2 if stage==0 else 1); short2=short1+2
        s_ext=states+([terminal] if terminal else [])
        if g[i,33]>.001 and short2<len(s_ext):
            if not(np.array_equal(array(s_ext[short1][5]),old[0]) and np.array_equal(array(s_ext[short2][5]),old[1])):
                raise ValueError(f"old auxiliary mismatch {path} {i}")
            stats["old_short_verified"]+=1
        for j,h in enumerate((1,3,5)):
            # Source's current turn may be half done (wall phase); identify
            # subsequent complete both-side round boundaries at source side's
            # stage0. Count current half turn as belonging to same round.
            q=idx+4*h-stage
            if q>=len(states): continue
            nxt=states[q]
            if nxt[0]!=side or nxt[1]!=0: raise ValueError("bad round boundary")
            # A terminal blocked player is excluded even if SGF did not append pass.
            if nxt[5]==0: continue
            future[i,2*j]=array(nxt[5]);future[i,2*j+1]=array(nxt[6])
            masks[i,j]=1;stats[f"h{h}_valid"]+=1
    return {"spatial":x,"global":glob,"extra":extra,"future":future,"future_mask":masks,**original}
def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=pathlib.Path);p.add_argument("out",type=pathlib.Path);p.add_argument("--max-files",type=int,default=16);p.add_argument("--seed",type=int,default=20261229); a=p.parse_args()
    paths=sorted(a.root.rglob("*.sgfs"))
    games,skipped=gather_games(paths); print("games",len(games),"skipped",skipped,flush=True)
    files=sorted(a.root.rglob("*.npz")); rng=np.random.default_rng(a.seed)
    files=[files[i] for i in rng.permutation(len(files))[:a.max_files]]
    stats=collections.Counter(games=len(games),skipped_games=skipped)
    a.out.mkdir(parents=True,exist_ok=True)
    for i,path in enumerate(files):
        data=relabel(path,games,stats)
        np.savez_compressed(a.out/f"batch-{i:03d}.npz",**data)
        print(i,path.name,dict(stats),flush=True)
    (a.out/"stats.json").write_text(json.dumps(dict(stats),indent=2))
if __name__=="__main__":main()
