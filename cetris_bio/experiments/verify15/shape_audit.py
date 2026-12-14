"""Exact median-policy agreement under uniformly ranked leaves and random child order."""
import json, statistics, math, itertools, sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
if not (Path(__file__).parent/'build.py').exists():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'orient14'))
import build,core

@lru_cache(None)
def size(t):
    return 1 if isinstance(t,int) else size(t[0])+size(t[1])

@lru_cache(None)
def decisions(ranks,left_size):
    """Return the two possible local median choices, including a deterministic keep on ties."""
    items=[]
    for L in itertools.combinations(ranks,left_size):
        R=tuple(x for x in ranks if x not in L)
        margin=sum(1 if x<y else -1 for x in L for y in R)
        # Removing the order within either child leaves all cross comparisons unchanged.
        m=statistics.median(L)-statistics.median(R)
        hits=sum(v==0 or (v<0)==(a>0) for v,a in [(margin,m),(-margin,-m)])
        items.append((L,R,hits,abs(margin),int(margin==0)))
    return items

@lru_cache(None)
def domains(tree,ranks):
    """Exact integer numerator over labelled leaves and all independent child orientations."""
    if isinstance(tree,int):return 1,1,0,1
    left,right=tree
    correct=all_n=regret=unchanged=0
    for L,R,hits,margin,tied in decisions(ranks,size(left)):
        a,b,c,d=domains(left,L)
        e,f,g,h=domains(right,R)
        correct+=a*e*hits
        all_n+=b*f*2
        regret+=(2-hits)*margin*b*f+2*(c*f+g*b)
        unchanged+=d*h*(1+tied)
    assert all_n==math.factorial(len(ranks))*(1<<(len(ranks)-1))
    return correct,all_n,regret,unchanged

def brute(tree):
    ranks=tuple(range(size(tree)))
    def variants(t):
        if isinstance(t,int):return [t]
        return [z for a in variants(t[0]) for b in variants(t[1]) for z in ((a,b),(b,a))]
    def assign(t,it):
        return next(it) if isinstance(t,int) else (assign(t[0],it),assign(t[1],it))
    ok=count=regret=unchanged=0
    for x in itertools.permutations(ranks):
        for t in variants(assign(tree,iter(x))):
            rows=build.rows(t)
            mask=sum(int(statistics.median(L)>statistics.median(R))<<i for i,(L,R) in enumerate(rows))
            c=core.count(''.join(map(str,ranks)),core.layout(t,mask))
            plain=core.count(''.join(map(str,ranks)),core.layout(t))
            m=sum(min(sum(x>y for x in L for y in R),sum(x<y for x in L for y in R)) for L,R in rows)
            assert c>=m
            ok+=int(c==m);count+=1;regret+=c-m;unchanged+=int(plain==m)
    return ok,count,regret,unchanged

def records():
    per_shape={}
    sizes={}
    for n in (6,7,8,9):
        numbers=[]
        for shape in build.pools(n)['test']:
            a,b,c,d=domains(shape,tuple(range(n)))
            if n==6:assert (a,b,c,d)==brute(shape)
            per_shape[core.shape(shape)]=dict(median_correct=a,total=b,excess=c,unchanged_correct=d)
            numbers.append((Fraction(a,b),Fraction(c,b),Fraction(d,b)))
        cols=[sum(c,Fraction())/len(numbers) for c in zip(*numbers)]
        sizes[n]=dict(shapes=len(numbers),median=float(cols[0]),excess=float(cols[1]),unchanged=float(cols[2]),
                      fractions=list(map(str,cols)))
    exact=[sum(Fraction(v['fractions'][i]) for v in sizes.values())/4 for i in range(3)]
    return dict(per_size=sizes,per_shape=per_shape,
                means=dict(median=float(exact[0]),excess=float(exact[1]),unchanged=float(exact[2])),
                exact_weighted_fractions=list(map(str,exact)))
if __name__=='__main__':print(json.dumps(records(),indent=2,sort_keys=True))
