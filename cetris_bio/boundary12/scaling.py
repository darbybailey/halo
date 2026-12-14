"""Test the block substitution argument on concrete expanded drawings."""
from verify12 import L,R,layouts,rule,pairs
from itertools import combinations
def expand(t,r):
    if isinstance(t,int):
        a=t*r
        for j in range(1,r):a=(a,t*r+j)
        return a
    return tuple(expand(u,r) for u in t)
def run():
    if not __debug__:raise RuntimeError('Assertions required')
    for r in (2,3,4):
        scores=[]
        for a,b in [(L,R),(R,L)]:
            worst=10**6;t=expand(b,r)
            for x in layouts(a):
                original={v:i for i,v in enumerate(x)}
                y=rule(b,original,[])
                # Alternate the internal orientations of consecutive blocks.
                X=tuple(i*r+j for i in x for j in (range(r) if i%2 else reversed(range(r))))
                ranks={v:i for i,v in enumerate(X)}
                Y=rule(t,ranks,[])
                assert tuple(v//r for v in Y[::r])==y
                count=sum(ranks[i]>ranks[j] for i,j in combinations(Y,2))
                assert count==r*r*(pairs(x)^pairs(y)).bit_count()
                worst=min(worst,count)
            scores.append(worst)
        assert scores==[16*r*r]*2
        print('r',r,'leaves',12*r,'heuristic',scores,'predicted optimum',15*r*r,'gap',r*r)
if __name__=='__main__':run()
