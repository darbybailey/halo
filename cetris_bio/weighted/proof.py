"""Check weighted tanglegrams by integer arithmetic. Standard Python 3.10+ only."""
from itertools import combinations
from fractions import Fraction
from pathlib import Path
import sys,json
L=(((0,(((1,4),7),((2,(8,10)),(3,(5,11))))),6),9)
R=((((((0,1),2),3),((4,(5,6)),(7,(8,9)))),10),11)
def arrange(t):
    if isinstance(t,int):return [(t,)]
    first,second=map(arrange,t)
    return [z for a in first for b in second for z in (a+b,b+a)]
def blocks(t,ans):
    if isinstance(t,int):return (t,)
    a,b=(blocks(u,ans) for u in t)
    ans.append((a,b))
    return a+b
def solve(a,b,w):
    layout=arrange(a)
    splits=[]
    order=blocks(b,splits)
    assert len(layout)==len(set(layout))==2**(len(w)-1)
    assert sorted(order)==list(range(len(w))) and len(splits)==len(w)-1
    best=heuristic=sum(w)**2
    audit=[]
    for ix,source in enumerate(layout):
        # Class i occupies the interval [r_i,r_i+w_i) in the fixed order.
        ranks={};u=0
        for k in source:ranks[k]=u;u+=w[k]
        def stats(part):
            compressed=sorted((ranks[k],w[k]) for k in part)
            n=sum(m for _,m in compressed)
            def at(q):
                for i,m in compressed:
                    if q<m:return i+q
                    q-=m
                raise AssertionError('Rank not found')
            total=sum((2*i+m-1)*m//2 for i,m in compressed)
            return n,total,at((n-1)//2)+at(n//2)
        c=h=0
        for x,y in splits:
            i,s,t=stats(x);j,u,v=stats(y)
            d=sum(w[p]*w[q] for p in x for q in y if ranks[p]>ranks[q])
            e=i*j-d
            c+=min(d,e)
            delta=s*j-u*i
            pick=(delta>0 if delta*(t-v)>0 else d>e)
            h+=e if pick else d
        audit.append((c,h))
        best=min(c,best);heuristic=min(h,heuristic)
    return dict(opt=best,rule=heuristic,optimal_orders=sum(c==best for c,h in audit),rule_orders=sum(h==heuristic for c,h in audit),example=audit[0])
def paircheck(a,b,w):
    # A second exact check uses a weighted Hamming distance on all unordered pairs.
    # Each integer lookup table covers at most 11 bits of the disagreement vector.
    pairs=list(combinations(range(len(w)),2))
    def mask(p):
        pos={v:i for i,v in enumerate(p)}
        return sum((pos[i]>pos[j])<<k for k,(i,j) in enumerate(pairs))
    left,right=([mask(p) for p in arrange(t)] for t in (a,b))
    tables=[]
    for start in range(0,len(pairs),11):
        chunk=pairs[start:start+11]
        table=[0]
        for i,j in chunk:table += [v+w[i]*w[j] for v in table]
        tables.append(table)
    best=sum(w)**2
    for x in left:
        for y in right:
            z=x^y;c=0
            for table in tables:
                c+=table[z&2047];z>>=11
                if c>=best:break
            best=min(best,c)
    return best
def verify(case,full=False):
    a,b,w=case['left'],case['right'],case['weights']
    assert 2<=len(w)<=12 and all(type(v) is int and v>0 for v in w)
    lr=solve(a,b,w);rl=solve(b,a,w)
    assert lr['opt']==rl['opt']==case['opt'] and lr['rule']==case['lr'] and rl['rule']==case['rl']
    if full:assert paircheck(a,b,w)==case['opt']
    h=min(lr['rule'],rl['rule']);c=case['opt'];n=sum(w)
    return dict(n=n,lr=lr,rl=rl,gap=h-c,ratio=str(Fraction(h,c)),coefficient=str(Fraction(h-c,n*n)))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    for case in json.loads(Path(__file__).with_name('bounds.json').read_text()):
        print(case['name'],verify(case,'--pairs' in sys.argv),flush=True)
