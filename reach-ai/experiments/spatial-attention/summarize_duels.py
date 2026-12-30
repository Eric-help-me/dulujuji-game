"""Summarize only complete color-swapped pairs; preserve original logs."""
from pathlib import Path
import json,math
here=Path(__file__).resolve().parent
names=['duel-visits','duel-time','duel-onnx-visits','duel-torchtime-expanded']
out={}
for name in names:
    p=here/(name+'.log')
    if not p.exists():continue
    groups={};recorded=0
    for line in p.read_text().splitlines():
        try:row=json.loads(line)
        except json.JSONDecodeError:continue
        if 'winner' not in row:continue
        recorded+=1;groups.setdefault(row['pair'],[]).append(row)
    games=[row for pair in groups.values() if len(pair)==2 and {r['candidate_side'] for r in pair}=={1,2} for row in pair]
    n=len(games)
    if not n:continue
    w=sum(x['winner']==x['candidate_side'] for x in games)
    loss=sum(x['winner']==3-x['candidate_side'] for x in games);draw=n-w-loss
    p=w/n;z=1.96;den=1+z*z/n;m=(p+z*z/(2*n))/den;e=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    result={'recorded_games':recorded,'complete_pairs':n//2,'candidate_wins':w,'candidate_losses':loss,'draws':draw,'win_fraction':p,'naive_independent_game_wilson_95':[m-e,m+e],'note':'Games paired by opening not independent; Wilson interval descriptive only'}
    for model in ['candidate','baseline']:
        stats=[r['stats'][str(r['candidate_side'] if model=='candidate' else 3-r['candidate_side'])] for r in games]
        a=sum(t['actions']-t.get('forced',0) for t in stats);v=sum(t['visits'] for t in stats);sec=sum(t['seconds'] for t in stats)
        nn=sum(t['eval_calls'] for t in stats) if all('eval_calls' in t for t in stats) else None
        result[model]={'nonforced_actions':a,'visits':v,'wall_seconds':sec,'cpu_seconds':sum(t.get('cpu_seconds',0.) for t in stats),'visits_per_action':v/max(a,1),'seconds_per_action':sec/max(a,1),'nn_calls':nn,'nn_calls_per_action':None if nn is None else nn/max(a,1),'nn_calls_per_second':None if nn is None else nn/max(sec,1e-9)}
    out[name]=result
(here/'duel-summary.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
