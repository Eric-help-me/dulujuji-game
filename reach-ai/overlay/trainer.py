"""CPU supervisor for the Dulujuji KataGomo branch. All paths relative to this project."""
import fcntl,json,math,os,re,resource,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path as P
os.chdir(P(__file__).resolve().parent)
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OMP_WAIT_POLICY="PASSIVE",PYTHONDONTWRITEBYTECODE="1")
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
root=P("live");root.mkdir(exist_ok=True)
def rd(n):return root/f'R{n:05d}'
def model(n):return rd(n)/'model/model.bin.gz'
def ck(n):return rd(n)/'train/checkpoint.ckpt'
def save(p,obj):
 t=p.with_suffix('.part');t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n');t.replace(p)
def get(p):return json.loads(p.read_text())
def tail(p):return p.read_text(errors='replace').splitlines()[-1] if p.is_file() and p.stat().st_size else ''
lock=open(root/'writer.lock','a')
def busy():
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:return True
 return False
def base():
 if not (root/'latest.json').exists():
  for src,dst in [(P('work/reach/train/checkpoint.ckpt'),ck(2)),(P('work/reach/models/Reach-R2/model.bin.gz'),model(2))]:
   dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
  save(root/'latest.json',dict(round=2,games=768,rows=55563,samples=86528,reference=2))
def status():
 isbusy=busy()
 a=get(root/'latest.json') if (root/'latest.json').exists() else {}
 s=get(root/'phase.json') if (root/'phase.json').exists() else {}
 d=rd(s.get('round',0))
 print(json.dumps(dict(running=isbusy,stop=P('STOP').exists(),completed=a,active=s,
   stage_log=tail(d/s.get('file',''))[-155:],last_eval=get(root/'last_eval.json') if (root/'last_eval.json').exists() else None)))
def run(n,stage,args,file,timeout):
 p=rd(n)/file
 save(root/'phase.json',dict(round=n,stage=stage,start=int(time.time()),file=file))
 with p.open('w') as f:
  t=subprocess.Popen(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),),start_new_session=True)
  until=time.monotonic()+timeout
  try:
   while t.poll() is None:
    if P('STOP').exists():raise SystemExit
    if time.monotonic()>until:raise TimeoutError(stage)
    time.sleep(1)
   if t.returncode:raise RuntimeError(f'{stage} exited {t.returncode}: {tail(p)}')
  finally:
   if t.poll() is None:
    os.killpg(t.pid,signal.SIGTERM)
    try:t.wait(timeout=8)
    except subprocess.TimeoutExpired:os.killpg(t.pid,signal.SIGKILL);t.wait()
def clean(p):
 if p.is_dir():shutil.rmtree(p)
def config(changes):
 s=P('results/round2.cfg').read_text()
 for k,v in changes.items():
  s,c=re.subn(fr'^{k}\s*=.*$',f'{k} = {v}',s,flags=re.M)
  if not c:s+=f'\n{k} = {v}\n'
 return s
def arena(n,b):
 d=rd(n);A=f'Reach-R{n}';B=f'Reach-R{b}'
 clean(d/'arena')
 cfg=config(dict(noResultRandRadius=0,numBots=2,botName0=A,botName1=B,nnModelFile0=model(n),nnModelFile1=model(b),numGamesTotal=48,numGameThreads=8,logGamesEvery=8,maxVisits=24,rootNoiseEnabled='false',numEigenThreadsPerModel=4,nnCacheSizePowerOfTwo=14,nnMutexPoolSizePowerOfTwo=11,rootPolicyTemperatureEarly=1,rootPolicyTemperature=1,nnPolicyTemperature=1,chosenMoveTemperatureEarly=0.45,chosenMoveTemperature=0.04,chosenMoveTemperatureHalflife=8,chosenMoveSubtract=0,chosenMovePrune=0))
 (d/'match.cfg').write_text(cfg)
 run(n,'match',['./katago','match','-config',d/'match.cfg','-sgf-output-dir',d/'arena'],'match.log',900)
 games=[dict(re.findall(r'(PB|PW|RE)\[([^\]]+)\]',g)) for p in (d/'arena').glob('*.sgfs') for g in p.read_text().splitlines() if g.startswith('(;')]
 assert len(games)==48 and sum(g['PB']==A for g in games)==24 and all({g['PB'],g['PW']}=={A,B} for g in games)
 wb,ww=[sum(g['P'+c]==A and g['RE'][0]==c for g in games) for c in 'BW']
 result=dict(candidate=n,opponent=b,visits=24,games=48,wins=wb+ww,black_wins=wb,white_wins=ww,draws=sum(g['RE'][0] not in 'BW' for g in games))
 save(d/'eval.json',result);return result
def commit(prev,n):
 d=rd(n); batch=get(d/'batch.json')
 assert (d/'trained').exists() and model(n).stat().st_size>10000 and ck(n).stat().st_size>50000
 samples,rows=map(int,re.findall(r'-s(\d+)-d(\d+)',(d/'train.log').read_text())[-1])
 assert samples>prev['samples'] and rows==prev['rows']+batch['rows']
 losses=json.loads(tail(d/'train/metrics_train.json'))
 assert all(math.isfinite(x) for x in losses.values() if isinstance(x,float))
 ref=prev['reference']
 if n%5==4:
  score=get(d/'eval.json') if (d/'eval.json').exists() else arena(n,ref)
  if score['wins']>=27:ref=n
  save(root/'last_eval.json',score)
 m=dict(round=n,games=prev['games']+batch['games'],rows=rows,samples=samples,visits=int(re.search(r'maxVisits\s*=\s*(\d+)',(d/'play.cfg').read_text())[1]),reference=ref,finished=int(time.time()),p0loss=round(losses['p0loss'],5),vloss=round(losses['vloss'],5))
 save(d/'summary.json',m);save(root/'latest.json',m);print(m,flush=True)
def trim(n,ref):
 d=rd(n)
 for k in ['shuffle','verify','export','inputs','selfplay','train/longterm_checkpoints']:clean(d/k)
 for p in (d/'train').glob('checkpoint_prev*.ckpt'):p.unlink()
 for p in P('work/reach/selfplay').iterdir():
  r=0 if p.name=='random' else int(p.name[7:]) if re.fullmatch(r'Reach-R\d+',p.name) else None
  if r!=None and r<n-16:clean(p)
 for p in root.glob('R[0-9]*'):
  j=int(p.name[1:])
  if j<n-4 and j not in [ref,2]:
   clean(p/'model');clean(p/'train')
   if j<n-35:clean(p)
def step():
 a=get(root/'latest.json'); n=a['round']+1; d=rd(n);d.mkdir(exist_ok=True)
 trim(n-1,a['reference'])
 if shutil.disk_usage('.').free<600*1024**2:raise RuntimeError('low disk space')
 tag=f'Reach-R{n-1}'
 if not (d/'played').exists():
  if not tail(d/'play.log').endswith('All cleaned up, quitting'):
   clean(d/'selfplay');(d/'selfplay').mkdir()
   inp=d/'inputs'/tag;inp.mkdir(exist_ok=True,parents=True)
   shutil.copy2(model(n-1),inp/'model.bin.gz')
   (d/'play.cfg').write_text(config({'maxVisits':64 if n<9 else 100}))
   run(n,'selfplay',['./katago','selfplay','-models-dir',d/'inputs','-output-dir',d/'selfplay','-config',d/'play.cfg','-max-games-total','256'],'play.log',2700)
  (d/'played').touch()
 if not (d/'batch.json').is_file():
  run(n,'ingest',[sys.executable,'ingest.py',d,tag],'ingest.log',180)
 if not (d/'trained').is_file():
  for p in ['shuffle','train','export','model','verify']:clean(d/p)
  run(n,'train',['bash','cycle.sh',d,f'Reach-R{n}',a['rows']+get(d/'batch.json')['rows'],ck(n-1)],'cycle.log',1500)
 commit(a,n)
def main():
 if sys.argv[1:]==['status']:return status()
 if busy():print('writer already running');return
 if P('STOP').exists():print('STOP set');return
 base()
 if sys.argv[1:]==['commit3']:return commit(get(root/'latest.json'),3)
 failures=0
 while not P('STOP').exists():
  try:step();failures=0
  except Exception as e:
   traceback.print_exc();failures+=1
   save(root/'error.json',dict(time=int(time.time()),error=str(e)[-500:]))
   for i in range(min(600,15*2**min(failures,5))):
    if P('STOP').exists():return
    time.sleep(1)
if __name__=='__main__':main()
