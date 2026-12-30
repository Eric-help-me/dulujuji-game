"""Trusted local chain + untrusted Dot data. Never extract paths or load weights from a worker."""
from pathlib import Path as P
import io, json, hashlib, re, zipfile, stat, os
import numpy as np

root=P('live')
def rd(n):return root/f'R{n:05d}'
def sha(x):return hashlib.sha256(x).hexdigest()
def check(cond,msg):
    if not cond:raise ValueError(msg)
def read(p):return json.loads(p.read_text())
def atomic(p,data):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,sort_keys=True)+'\n')
    t.replace(p)
def unique(pairs):
    d=dict(pairs);check(len(d)==len(pairs),'duplicate JSON key');return d
def chain(n):
    p=rd(n)/'dot-ledger.json'
    state=read(p) if p.exists() else {'batches':{},'models':{},'games':0,'rows':0}
    check(not state['batches'] or state['round']==n,'ledger mismatch')
    check(p.exists() or not any(rd(j).joinpath('dot-ledger.json').exists() for j in range(max(n-16,0),n)),'missing ledger')
    for j in range(max(0,n-16),n+1):
        f=rd(j)/'model/model.bin.gz'
        if f.is_file():
            digest=sha(f.read_bytes())
            check(state['models'].setdefault(str(j),digest)==digest,'model changed')
    return state
def hashes(y):
    v=y[:,41:47]
    check((v==v.astype(np.uint32)).all() and (v<2**22).all(),'bad ID')
    return {'%016X%016X'%(h+(i<<22)+(j<<44),a+(b<<22)+(c<<44)) for a,b,c,h,i,j in v.astype(int).tolist()}
def gameids(lines):
    return {re.search(r'gameHash=([0-9A-F]{32}),',g)[1] for g in lines}
def window(n):
    # Actual oldest source selected by the preceding shuffle. Also require retained data.
    p=rd(n)/'shuffle.log'
    limits=re.findall(r'Using: .*?/Reach-R(\d+)/',p.read_text()) if p.exists() else []
    return max(n-16,int(limits[-1]) if limits else n-4)
def inspect_batch(p,n,state,seen,spec,cfg):
    check(p.is_file() and not p.is_symlink() and p.stat().st_size<32000000,'archive size')
    with zipfile.ZipFile(p) as z:
        entries=z.infolist();names={e.filename for e in entries}
        check(len(entries)==len(names)<=160 and sum(e.file_size for e in entries)<48000000,'archive limits')
        for e in entries:
            check(e.orig_filename==e.filename and stat.S_IFMT(e.external_attr>>16) in (0,stat.S_IFREG) and
                  re.fullmatch(r'manifest\.json|play\.(cfg|log)|data/(?:sgfs/[A-Za-z0-9-]+\.sgfs|tdata/[A-Za-z0-9-]+\.npz)',e.filename),'unsafe path')
        check(z.getinfo('manifest.json').file_size<65536,'manifest size')
        m=json.loads(z.read('manifest.json'),object_pairs_hook=unique)
        b=m['batch_id'];base=m['base_round']
        check(all(type(m[k])==int for k in ('base_round','schema','games','rows','visits')) and m['schema']==1 and m['worker']=='dot' and m['visits']==100,'schema')
        check(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,63}',b) and p.name==f'Dulujuji-DotData-R{base}-{b}.zip','batch ID')
        check(b not in state['batches'],'duplicate')
        check(window(n)<=base<=n and (base==n or P(f'work/reach/selfplay/Reach-R{base}').is_dir()),'outside replay')
        check(state['models'][str(base)]==m['model_sha256'],'wrong base')
        check(set(m['files']) in (names-{'manifest.json'},names-{'manifest.json','play.log','play.cfg'}) and 0<m['games']<=512 and 0<m['rows']<=60000,'inventory')
        data={k:z.read(k) for k in m['files']}
        check(all(sha(v)==m['files'][k] for k,v in data.items()),'file digest')
        zlog,zcfg=z.read('play.log'),z.read('play.cfg');data={k:v for k,v in data.items() if k.startswith('data/')}
    tag=f'Reach-R{base}'
    log=zlog.decode()
    check(zcfg==cfg and re.findall(r'(?m)^maxVisits\s*=\s*(\d+)',log)==['100'] and
          set(re.findall(r'Model name: (\S+)',log))=={tag} and set(re.findall(r'Model version (\d+)',log))=={'11'} and log.strip().endswith('All cleaned up, quitting'),'config or model')
    games=[g for k,x in data.items() if k.endswith('.sgfs') for g in x.decode().splitlines() if g]
    check(len(games)==m['games'] and all(g.startswith(f'(;FF[4]GM[1]SZ[10]PB[{tag}]PW[{tag}]') and re.search(r'RE\[([BW])\+\].* result=\1\+\]\)$',g) for g in games),'SGFs')
    ids=gameids(games)
    check(len(ids)==len(games) and not ids.intersection(seen),'replayed game')
    rows=0; matched=set()
    for k,x in data.items():
        if not k.endswith('.npz'):continue
        with zipfile.ZipFile(io.BytesIO(x)) as a:
            check(sorted(a.namelist())==sorted(t for t in spec) and sum(e.file_size for e in a.infolist())<16000000,'NPZ members')
            for t in spec:
                with a.open(t) as f:
                    fmt=np.lib.format.read_magic(f)
                    check(fmt==(1,0),'NPY format')
                    shape,order,dtype=np.lib.format.read_array_header_1_0(f)
                    check(0<shape[0]<=4096 and (shape[1:],dtype)==spec[t] and not order,'NPY structure')
        with np.load(io.BytesIO(x),allow_pickle=False) as d:
            y=d['globalTargetsNC'];rows+=len(y);matched.update(hashes(y))
            check(all(len(d[t])==len(y) and np.isfinite(d[t]).all() for t in spec),'bad row')
            check((y[:,0]+y[:,1]==1).all() and (y[:,2]==0).all() and (d['policyTargetsNCMove'][:,0].sum(1)>0).all(),'targets')
    check(rows==m['rows'] and matched==ids,'rows or game IDs')
    record=dict(batch_id=b,base_round=base,model_sha256=m['model_sha256'],games=len(ids),rows=rows,round=n+1,
                source=p.name,sha256=sha(p.read_bytes()),game_ids=sorted(ids),black_wins=sum('RE[B+' in g for g in games))
    return record,data

def confirm(r):
    b=read(r/'batch.json')
    if not b.get('dot_games'):return
    ledger=read(r/'dot-ledger.json')
    actual=set();total=0
    for f in (r/'shuffle/train').glob('*.npz'):
        with np.load(f,allow_pickle=False) as d:
            y=d['globalTargetsNC'];actual.update(hashes(y));total+=len(y)
    counts={i:len(actual.intersection(ledger['batches'][i]['game_ids'])) for i in b['dot_ids']}
    check(all(counts.values()),'no Dot games in shuffle')
    check('OK reach games 4' in (r/'reload.log').read_text(),'reload')
    atomic(r/'dot-proof.json',dict(shuffled_games=counts,shuffled_rows=total))

if __name__=='__main__':
    import sys
    confirm(P(sys.argv[1]))
