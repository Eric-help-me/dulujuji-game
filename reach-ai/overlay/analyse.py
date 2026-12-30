"""Use the original KataGomo Dulujuji GTP engine to analyse a line of moves."""
import argparse
from pathlib import Path
import re
import subprocess

record='e4 f5 g6 d3 f3 e7 g4 e2 c1 g5 f4 b1 c3 e4 g8 c4 f7 h9 i9 i8 g7 j9 i10 g8 f7 h10 i9 e6 i4 i10'.split()
def to_gtp(x):
    if not re.fullmatch('[a-j](?:10|[1-9])',x):
        raise ValueError('棋格应为 a1 至 j10')
    return 'ABCDEFGHJK'[ord(x[0])-97]+x[1:]
def from_gtp(x):
    if x.lower() in ['pass','resign']:return x.lower()
    return 'abcdefghij'['ABCDEFGHJK'.index(x[0].upper())]+x[1:]
def analyse(engine,model,cfg,moves,visits):
    args=[str(Path(engine).resolve()),'gtp','-model',str(model),'-config',str(cfg),'-override-config','maxVisits='+str(visits)]
    def color(i):return 'bw'[(i//2)%2]
    cmds=['boardsize 10','clear_board']+['play '+color(i)+' '+to_gtp(x.lower()) for i,x in enumerate(moves)]
    n=1 if len(moves)%2 else 2
    cmds+=['genmove '+color(len(moves))]*n+['quit']
    proc=subprocess.run(args,input='\n'.join(cmds)+'\n',text=True,capture_output=True,timeout=180)
    lines=[l for l in proc.stdout.splitlines() if l.startswith(('=','?'))]
    if proc.returncode or len(lines)!=len(cmds):raise RuntimeError(proc.stderr[-900:]+'\n'+proc.stdout[-500:])
    for i,l in enumerate(lines):
        if l.startswith('?') and not any(x.lower()=='= pass' for x in lines[:i]):raise ValueError(cmds[i]+' '+l)
    result=[]
    for s in lines[-n-1:-1]:
        result.append(from_gtp(s[1:].strip()))
        if result[-1] in ['pass','resign']:break
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--engine',default='./katago')
    p.add_argument('--model',default='work/reach/models/Reach-R198/model.bin.gz')
    p.add_argument('--config',default='gtp.cfg')
    p.add_argument('--visits',type=int,default=128)
    p.add_argument('--moves',nargs='*',help='依次写入移动和墙位，使用视频坐标，例如 e4 f5 g6 d3')
    a=p.parse_args()
    if not 2<=a.visits<=100000: p.error('visits 应在 2 至 100000 之间')
    for seq in ([a.moves] if a.moves is not None else [[],record[:20],record[:28]]):
        result=analyse(a.engine,a.model,a.config,seq,a.visits)
        side='黑白'[(len(seq)//2)%2]
        if result[0] in ['pass','resign']: msg='无路可走或认输'
        elif len(seq)%2:msg='墙放 '+result[0]
        else:msg='走 '+result[0]+'，墙放 '+result[1]
        print(f'第 {len(seq)//2+1} 手，{side}方{msg}')
