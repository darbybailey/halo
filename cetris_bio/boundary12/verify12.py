"""Independent exhaustive verification. Python 3.10+, no packages or network."""
from itertools import combinations
from statistics import median
from fractions import Fraction
import json
L=(((0,(((1,4),7),((2,(8,10)),(3,(5,11))))),6),9)
R=((((((0,1),2),3),((4,(5,6)),(7,(8,9)))),10),11)
def layouts(t):
    if isinstance(t,int):return [(t,)]
    a,b=map(layouts,t)
    return [s for l in a for r in b for s in (l+r,r+l)]
def direct(x,y):
    return sum(y.index(i)>y.index(j) for i,j in combinations(x,2))
def pairs(x):
    return sum((x.index(i)>x.index(j))<<k for k,(i,j) in enumerate(combinations(range(12),2)))
def rule(t,rank,mistakes):
    if isinstance(t,int):return (t,)
    a,b=(rule(u,rank,mistakes) for u in t)
    x,y=([rank[i] for i in part] for part in (a,b))
    d=median(x)-median(y)
    e=Fraction(sum(x),len(x))-Fraction(sum(y),len(y))
    keep=sum(i>j for i in x for j in y)
    swap=len(x)*len(y)-keep
    flip=(d>0) if d*e>0 else keep>swap
    if (swap if flip else keep)>min(keep,swap):
        mistakes.append(dict(ranks=[sorted(x),sorted(y)],costs=[keep,swap],flip=flip))
    return b+a if flip else a+b
def run():
    if not __debug__:raise RuntimeError('Run with assertions')
    a,b=map(layouts,[L,R])
    for s in [a,b]:
        assert len(s)==len(set(s))==2048
        assert all(sorted(x)==list(range(12)) for x in s)
    sa,sb=([pairs(x) for x in seq] for seq in (a,b))
    best=67;opt=[]
    for i,x in enumerate(sa):
        for j,y in enumerate(sb):
            k=(x^y).bit_count()
            if k<best:best=k;opt=[]
            if k==best:opt.append((i,j))
    assert best==15 and (0,0) in opt
    assert all(direct(a[i],b[j])==best for i,j in opt)
    out=dict(n=12,pairs=len(a)*len(b),minimum=best,optima=len(opt),example=[a[0],b[0]])
    for name,seq,other,t in [('forward',a,b,R),('reverse',b,a,L)]:
        legal=set(other);errors=[];minimum=67
        for i,x in enumerate(seq):
            misses=[]
            y=rule(t,{v:j for j,v in enumerate(x)},misses)
            assert y in legal
            val=direct(x,y)
            assert val==(pairs(x)^pairs(y)).bit_count()
            minimum=min(minimum,val)
            if i==0:errors=misses
        assert minimum==16 and errors
        out[name]=dict(minimum=minimum,at_example=errors)
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
