"""Reachability features from actual Dulujuji state only, no future inputs.
C++ reference: cpp/game/board.cpp Board::calculateLegalMap().
Planes 0..7: own legal, opp legal, own non-ray component, opp non-ray
component, own legal-only, opp legal-only, shared legal, empty inaccessible.
All exclude occupied squares and offboard. On wall phase both legal maps
are hypothetical movement potential on the current post-move board.
"""
import numpy as np

SIZE=10
ALL=(1 << 100)-1
LEFT=sum(1<<(10*i) for i in range(10))
RIGHT=LEFT<<9

def bits(a):
    return sum(1<<int(i) for i in np.flatnonzero(a))
def array(b):
    return np.fromiter(((b>>i)&1 for i in range(100)),dtype=np.uint8,count=100).reshape(10,10)
def expand(b):
    return (((b&~RIGHT)<<1)|((b&~LEFT)>>1)|(b<<10)|(b>>10))&ALL
def flood(start,empty):
    a=start
    while True:
        n=a|(expand(a)&empty)
        if a==n:
            return a&empty
        a=n
def attack_rays(piece,empty):
    rays=0
    for fn in (lambda b:(b&~RIGHT)<<1,lambda b:(b&~LEFT)>>1,lambda b:b<<10,lambda b:b>>10):
        p=fn(piece)&empty
        while p:
            rays|=p
            p=fn(p)&empty
    return rays
def reach_bitsets(mask,own,opp,wall):
    if (own.bit_count()!=1 or opp.bit_count()!=1 or
            (own&opp) or ((own|opp)&wall) or (own|opp|wall)&~mask):
        raise ValueError("invalid pieces/walls")
    empty=mask&~(own|opp|wall)
    a=flood(own,empty&~attack_rays(opp,empty))
    b=flood(opp,empty&~attack_rays(own,empty))
    return a,b,flood(own,empty),flood(opp,empty),a&~b,b&~a,a&b,empty&~(a|b)
def spatial_features(x):
    """x[..., C,H,W] with C >= 4. Own/opponent are relative to next player."""
    x=np.asarray(x)
    if x.shape[-2:]!=(10,10) or x.shape[-3]<4:
        raise ValueError("expected [...,>=4,10,10]")
    return np.stack([np.stack([array(b) for b in reach_bitsets(*map(bits,row[:4]))]) for row in x.reshape((-1,*x.shape[-3:]))]).reshape((*x.shape[:-3],8,10,10))

def feature_masks(own,opp,wall):
    return reach_bitsets(ALL,own,opp,wall)

def position_planes(own,opp,wall):
    return np.stack([array(b) for b in (ALL,own,opp,wall)])
