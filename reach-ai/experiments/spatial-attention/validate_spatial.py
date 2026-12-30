"""Independent regression checks, derived from actual saved NPZ rows."""
import argparse,glob,json,time
import numpy as np
from spatial_features import spatial_features

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",nargs="?",default="relabeled")
    a=p.parse_args()
    counts={"rows":0,"stage0":0,"h1":0,"h3":0,"h5":0}
    for f in sorted(glob.glob(a.data+"/batch-*.npz")):
        with np.load(f,allow_pickle=False) as d:
            x=d["spatial"];extra=d["extra"];future=d["future"];valid=d["future_mask"]
            s0=d["global"][:,0]==0
            assert np.array_equal(x[s0,4],extra[s0,0])
            assert np.array_equal(spatial_features(x),extra)
            assert np.isin(future,[0,1]).all()
            assert np.isin(valid,[0,1]).all()
            assert ((valid[:,1]<=valid[:,0])&(valid[:,2]<=valid[:,1])).all()
            for j in range(3):assert not future[valid[:,j]==0,2*j:2*j+2].any()
            # Current feature derivation ignores every other spatial channel
            # and all global/target channels, including any target/suffix.
            x2=x.copy();x2[:,4:]=1-x2[:,4:]
            assert np.array_equal(spatial_features(x2),extra)
            for k in range(4):
                for mirror in (False,True):
                    def sym(z):
                        zz=np.rot90(z,k,axes=(-2,-1))
                        return zz[...,::-1] if mirror else zz
                    assert np.array_equal(spatial_features(sym(x[:25])),sym(extra[:25]))
            counts["rows"]+=len(x);counts["stage0"]+=int(s0.sum())
            for j,h in enumerate((1,3,5)):counts[f"h{h}"]+=int(valid[:,j].sum())
    assert counts["rows"]>0
    print(json.dumps(counts,indent=2));print("PASS current map, no extra input leakage, 8 symmetries, labels/masks")
if __name__=="__main__":main()
