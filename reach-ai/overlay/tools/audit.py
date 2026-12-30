def idx(s):
 return (int(s[1:])-1)*10+ord(s[0])-97
def pretty(i):return chr(97+i%10)+str(i//10+1)
B=set(range(100))
N={i:{j for j in B if abs(j%10-i%10)+abs(j//10-i//10)==1} for i in B}
def ray(i,d):
 while i+d in N[i]:
  i+=d
  yield i
rays={i:[list(ray(i,d)) for d in (1,-1,10,-10)] for i in B}
def atk(i,w):
 out={i}
 for r in rays[i]:
  for j in r:
   if j in w: break
   out.add(j)
 return out
def moves(i,j,w):
 barrier=atk(j,w)|w
 assert i not in barrier
 seen={i}
 now={i}
 while now:
  now=set.union(*(N[x] for x in now))-barrier-seen
  seen|=now
 return seen-{i}
from collections import Counter
from pathlib import Path
import re
def read_cell(t): return (9-(ord(t[1])-97))*10+ord(t[0])-97
def review(folder):
 stats=Counter()
 seen=set()
 for f in sorted(folder.glob('*.sgfs')):
  for line in f.read_text().splitlines():
   g=dict(re.findall(r'(PB|PW|RE)\[([^\]]+)\]',line))
   z=re.findall(r';([BW])\[([a-j]*)\]',line)
   assert len(z)%2==1 and z[-1][1]==''
   i,j=idx('e5'),idx('f6')
   w=set()
   stats['games']+=1
   seen.add(tuple(z))
   for k in range(0,len(z)-1,2):
    c='BW'[(k//2)%2]
    assert z[k][0]==z[k+1][0]==c
    m,b=read_cell(z[k][1]),read_cell(z[k+1][1])
    assert m in moves(i,j,w)
    assert b in B-w-{m,j}
    stats['turns']+=1
    w.add(b)
    i,j=j,m
   assert not moves(i,j,w)
   assert z[-1][0]=='BW'[(len(w))%2]
   winner='W' if z[-1][0]=='B' else 'B'
   assert g['RE']==winner+'+'
   stats[g['P'+winner]+' wins as '+winner]+=1
 stats['distinct lines']=len(seen)
 print(folder.name,dict(stats))
if __name__=='__main__':
 for key in ('random-100','Reach-R1-40'):
  review(Path(__file__).resolve().parent.parent/'results'/key)
