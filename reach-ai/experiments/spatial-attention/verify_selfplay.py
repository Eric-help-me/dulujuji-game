"""Independent native replay + converter roundtrip for completed selfplay games."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from duel import State
from selfplay_targets import convert_game

def verify(root):
    summary={'games':0,'rows':0,'root_visits':0,'nn_calls':0,'winner':{'black':0,'white':0,'draw':0},
             'short_valid':0,'future_valid':[0,0,0],'seconds_workers':0.}
    for p in sorted(root.glob('game-*.meta.json')):
        base=p.name.removesuffix('.meta.json')
        t=json.loads((root/(base+'.json')).read_text());m=json.loads(p.read_text())
        assert all(t[k]==v for k,v in m.items() if k!='rows')
        records=t['records']
        assert m['rows']==len(records)
        s=State()
        for r in records:
            x,g,l=s.inputs()
            assert r['side']==s.player and r['stage']==s.stage
            assert np.array_equal(r['spatial'],x) and np.array_equal(r['global'],g)
            vs=np.asarray(r['visits'])
            assert vs.sum()==t['visits']-1 and vs[~l].sum()==0 and l[r['action']]
            assert r['root_visits']==t['visits']
            s=s.child(r['action'])
        assert s.winner==t['winner']
        arrays=convert_game(records,s.winner,t['game_id'])
        with np.load(root/(base+'.npz'),allow_pickle=False) as actual:
            assert set(actual.files)==set(arrays)
            assert all(np.array_equal(actual[k],arrays[k]) for k in arrays)
        summary['games']+=1;summary['rows']+=len(records)
        summary['root_visits']+=len(records)*t['visits']
        summary['nn_calls']+=t['nn_calls']
        summary['winner'][{0:'draw',1:'black',2:'white'}[s.winner]]+=1
        summary['short_valid']+=int(np.count_nonzero(arrays['globalTargetsNC'][:,33]))
        summary['future_valid']=(np.array(summary['future_valid'])+arrays['future_mask'].sum(0).astype(int)).tolist()
        summary['seconds_workers']+=t['seconds']
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    d=verify(a.root);print(json.dumps(d,indent=2))
    if a.output:a.output.write_text(json.dumps(d,indent=2))
