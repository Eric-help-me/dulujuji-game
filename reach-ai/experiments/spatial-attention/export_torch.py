"""Export compact executable model graph from a committed candidate checkpoint."""
import sys,torch,numpy as np
from candidate_model import load_candidate,Inference
torch.set_num_threads(1)
ck,output=sys.argv[1:3]
z=np.load('relabeled/batch-000.npz')
s,g,e=(torch.from_numpy(z[k][:1].copy()).float().contiguous() for k in ['spatial','global','extra'])
m=Inference(load_candidate(ck)).eval()
ep=torch.export.export(m,(s,g,e))
torch.export.save(ep,output)
reloaded=torch.export.load(output).module()
with torch.no_grad():assert all(torch.equal(a,b) for a,b in zip(m(s,g,e),reloaded(s,g,e)))
print('verified exact')
