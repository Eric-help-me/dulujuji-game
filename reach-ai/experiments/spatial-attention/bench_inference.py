from duel import *
from spatial_features import spatial_features
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
a=Evaluator(HERE/'baseline-inference.onnx');b=Evaluator(HERE/'candidate-inference.onnx',spatial_features)
rng=np.random.default_rng(123)
positions=[];s=State()
for _ in range(100):
    if s.winner>=0:s=State()
    x,g,l=s.inputs();positions.append((x,g));s=s.child(int(rng.choice(np.flatnonzero(l))))
for x,g in positions[:10]:a(x,g);b(x,g)
timings={'baseline':[],'candidate':[]}
for idx,(x,g) in enumerate(positions):
    for name,model in ([('baseline',a),('candidate',b)] if idx%2==0 else [('candidate',b),('baseline',a)]):
        st=time.perf_counter_ns();model(x,g);timings[name].append((time.perf_counter_ns()-st)*1e-6)
out={name:{'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95)),'mean_ms':float(np.mean(v))} for name,v in timings.items()}
(HERE/'duel-inference-latency.json').write_text(json.dumps({'samples':100,'backend':'onnxruntime CPU single thread, candidate includes feature extraction','statistics':out,'raw_ms':timings},indent=2))
print(out)
