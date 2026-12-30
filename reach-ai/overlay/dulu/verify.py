"""Check shapes, phases, value signs and future legal-map targets in unsampled CPU test data."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np

def verify(folder, mode):
    games = defaultdict(dict)
    for f in Path(folder).glob('*/tdata/*.npz'):
        with np.load(f) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files)
            binary = np.unpackbits(z['binaryInputNCHWPacked'],axis=2)[:,:,:100]
            glob = z['globalInputNC']
            value = z['globalTargetsNC']
            spatial = z['valueTargetsNCHW'].reshape(len(value),5,100)
            policy = z['policyTargetsNCMove'][:,0,:]
            assert binary.shape[1:] == (22,100) and glob.shape[1]==19
            assert policy.shape[1]==101 and np.all(policy.sum(1)>0)
            for i,g in enumerate(value):
                key = tuple(g[41:47])
                idx = int(g[51])
                assert idx not in games[key]
                games[key][idx]=(int(glob[i,0]),int(g[0]),g[33],binary[i,4].copy(),
                                 spatial[i,2:4].copy(),bool(policy[i,-1]))
                assert g[0] + g[1] == 1 and g[2] == 0
    assert games, 'No complete self-play output'
    maps = rows = 0
    for game in games.values():
        assert len(game)%2==1 and set(game)==set(range(len(game)))
        z = game[0][1]
        for i,(phase,win,weight,dests,labels,passed) in game.items():
            assert phase==i%2 and win==(z if (i//2)%2==0 else 1-z)
            assert passed==(i==len(game)-1)
            if passed:
                assert win==0 and not dests.any()
            if mode=='reach':
                j = i + 2 - phase
                if j+2<len(game):
                    assert np.isclose(weight,0.1)
                    assert np.array_equal(labels[0],game[j][3])
                    assert np.array_equal(labels[1],game[j+2][3])
                    maps+=2
                else:
                    assert weight==0
            else:
                assert weight==1 and (np.abs(labels).sum(1)==2).all()
            rows+=1
    print('OK',mode,'games',len(games),'rows',rows,'future mobility maps matched',maps)
if __name__=='__main__':
    verify(sys.argv[1],sys.argv[2])
