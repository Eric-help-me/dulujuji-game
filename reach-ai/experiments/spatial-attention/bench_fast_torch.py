import time,json,numpy as np,torch
from duel import State,Evaluator
from spatial_features import spatial_features
from fast_spatial import spatial_features as fast
torch.set_num_threads(1);torch.set_num_interop_threads(1)
a=Evaluator('baseline-inference.pt2');b=Evaluator('candidate-inference-portable.pt2',spatial_features);c=Evaluator('candidate-inference-portable.pt2',fast)
rng=np.random.default_rng(79);states=[];s=State()
for _ in range(100):
 if s.winner>=0:s=State()
 x,g,l=s.inputs();states.append((x,g));s=s.child(int(rng.choice(np.flatnonzero(l))))
for x,g in states[:10]:
 for m in (a,b,c):m(x,g)
times=[[],[],[]]
for i,(x,g) in enumerate(states):
 ref=b(x,g);new=c(x,g)
 assert all(np.array_equal(q,w) for q,w in zip(ref,new))
 for j in np.roll(np.arange(3),i%3):
  t=time.perf_counter_ns();(a,b,c)[j](x,g);times[j].append((time.perf_counter_ns()-t)*1e-6)
r={name:{'median_ms':float(np.median(y)),'p95_ms':float(np.percentile(y,95))} for name,y in zip(('baseline','candidate_python','candidate_native'),times)}
print(r);open('fast-torch-benchmark.json','w').write(json.dumps(r,indent=2))
