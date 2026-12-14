"""Independent expanded-leaf check. Uses integer ranks of individual leaves, without weights."""
from statistics import median
from itertools import combinations
from pathlib import Path
from fractions import Fraction
import json
def orders(t):
    if type(t)==int:return [[t]]
    a,b=map(orders,t)
    return [x+y for x in a for y in b]+[y+x for x in a for y in b]
def fork(seq):
    if len(seq)==1:return seq[0]
    cut=len(seq)//2
    return [fork(seq[:cut]),fork(seq[cut:])]
def expand(tree,groups):
    if type(tree)==int:return fork(groups[tree])
    return [expand(q,groups) for q in tree]
def direct(s):
    return sum(i>j for i,j in combinations(s,2))
def exact_and_rule(t,pos):
    if type(t)==int:return [pos[t]],[pos[t]]
    (a,x),(b,y)=[exact_and_rule(q,pos) for q in t]
    cheaper=sum(i>j for i in a for j in b)*2>len(a)*len(b)
    exact=b+a if cheaper else a+b
    m=median(x)-median(y)
    u=sum(x)*len(y)-sum(y)*len(x)
    reverse=u>0 if u*m>0 else cheaper
    return exact,(y+x if reverse else x+y)
def check(c):
    w=c['weights'];n=sum(w);groups=[];p=0
    for size in w:groups.append(list(range(p,p+size)));p+=size
    assert p==n
    for a,b,expected in [('left','right','lr'),('right','left','rl')]:
        y=expand(c[b],groups)
        best=n*n;rule=n*n
        for ix,x in enumerate(orders(c[a])):
            # Reversing the leaves inside some matched blocks exercises the internal sorting.
            perm=[i for g in x for i in (groups[g] if (ix+g)%2 else groups[g][::-1])]
            rank={v:i for i,v in enumerate(perm)}
            exact,proposal=exact_and_rule(y,rank)
            assert sorted(exact)==sorted(proposal)==list(range(n))
            best=min(best,direct(exact));rule=min(rule,direct(proposal))
        assert (best,rule)==(c['opt'],c[expected])
        print(n,a,'direct count',best,rule,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    cases=json.loads(Path(__file__).with_name('bounds.json').read_text())
    for c in cases:
        if sum(c['weights'])<=110:check(c)
