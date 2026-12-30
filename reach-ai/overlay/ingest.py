from dotdata import *
import sys, shutil, traceback

r=P(sys.argv[1]);tag=sys.argv[2];n=int(tag[7:])
src=r/'selfplay'/tag
dst=P('work/reach/selfplay')/tag
check((r/'played').exists() and 'All cleaned up, quitting' in (r/'play.log').read_text(),'incomplete')
check(read(root/'latest.json')['round']==n and r==rd(n+1),'round mismatch')
loc=dst if dst.exists() else src
games=[g for f in (loc/'sgfs').glob('*.sgfs') if not f.name.startswith('dot-') for g in f.read_text().splitlines() if g.startswith('(;')]
check(len(games)==256,'local game count')
rows=0
for f in (loc/'tdata').glob('*.npz'):
    if f.name.startswith('dot-'):continue
    with np.load(f,allow_pickle=False) as d:
        y=d['globalTargetsNC']
        check(np.isfinite(y).all() and np.isfinite(d['policyTargetsNCMove']).all(),'local values')
        if not rows:spec={k:(d[k].shape[1:],d[k].dtype) for k in d.files}
        rows+=len(y)
check(rows>0,'local rows')
state=chain(n);state['round']=n+1
if not dst.exists():
    stage=r/'dot-stage'
    if stage.exists():shutil.rmtree(stage)
    shutil.copytree(src,stage,copy_function=os.link)
    seen=gameids(games)
    for item in state['batches'].values():seen.update(item['game_ids'])
    for f in dst.parent.glob('*/sgfs/*.sgfs'):
        seen.update(re.findall(r'gameHash=([0-9A-F]{32}),',f.read_text()))
    pilot=not state['batches']
    pending=[];rejected={}
    for p in sorted((root/'dot/inbox').rglob('Dulujuji-DotData-R*.zip'),key=lambda p:p.stat().st_size):
        if any(t['source']==p.name for t in state['batches'].values()):continue
        try:
            rec,files=inspect_batch(p,n,state,seen,spec,(r/'play.cfg').read_bytes())
            if rec['games']>(64 if pilot else 512):
                rejected[p.name]='waiting for small pilot';continue
        except Exception as e:
            rejected[p.name]=str(e)[:180];traceback.print_exc();continue
        prefix='dot-'+rec['sha256'][:24]+'-'
        for i,(k,x) in enumerate(sorted(files.items())):
            target=stage/P(k).parent.name/(prefix+str(i)+P(k).suffix)
            with target.open('xb') as stream:stream.write(x)
        pending.append(rec)
        break
    atomic(r/'dot-review.json',rejected)
    atomic(stage/'dot.json',pending)
    if P('STOP').exists():raise SystemExit(1)
    stage.rename(dst)
pending=read(dst/'dot.json') if (dst/'dot.json').exists() else []
for item in pending:
    check(item['round']==n+1 and item['batch_id'] not in state['batches'],'pending batch mismatch')
    state['batches'][item['batch_id']]=item
    for k in ('games','rows'):state[k]+=item[k]
dg=sum(t['games'] for t in pending);dr=sum(t['rows'] for t in pending)
check(sum(len(f.read_text().splitlines()) for f in (dst/'sgfs').glob('dot-*.sgfs'))==dg,'Dot count')
check(sum(len(np.load(f)['globalTargetsNC']) for f in (dst/'tdata').glob('dot-*.npz'))==dr,'Dot rows')
atomic(r/'dot-ledger.json',state)
batch=dict(games=256+dg,rows=rows+dr,local_games=256,local_rows=rows,dot_games=dg,dot_rows=dr,
           dot_ids=[t['batch_id'] for t in pending],black_wins=sum('RE[B+' in g for g in games)+sum(t['black_wins'] for t in pending))
atomic(r/'batch.json',batch)
print(batch)
