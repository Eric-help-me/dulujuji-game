"""Summarize a check_dulu CSV without choosing walls on the evaluation half."""
import csv
import sys
from pathlib import Path
from statistics import mean

path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('opening_e4_20k.csv')
with path.open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==98 and len({r['wall'] for r in rows})==98
n=int(rows[0]['replicas'])
assert n>1 and all(n==int(r['replicas']) for r in rows)
rows.sort(key=lambda r:(int(r['wins_first_half']),r['wall']))
lo,hi=rows[:10],rows[-10:]
for k,count in [('wins_first_half',n//2),('wins_second_half',n-n//2)]:
    a,b=[mean(int(r[k])/count for r in group)*100 for group in (hi,lo)]
    print(f'{k}: top 10 = {a:.3f}%, bottom 10 = {b:.3f}%, gap = {a-b:.3f} pp')
rates=[int(r['black_wins'])/n for r in rows]
print(f'{n*len(rows)} random continuations, range {min(rates):.3%} to {max(rates):.3%}')
for r in rows:
    if r['wall'] in ('e5','f5'):
        print(r['wall'],r['white_destinations'],f"{int(r['black_wins'])/n:.3%}")
