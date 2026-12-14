"""Compose model masks into a two-sided candidate proof. No optimum or key at inference."""
from pathlib import Path
import sys
if not (Path(__file__).resolve().parent/'build.py').exists():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'orient14'))
import build, core

def reduce_right(b,x):
    rank={int(d):j for j,d in enumerate(x)}
    def visit(t):
        if isinstance(t,int):return rank[t]
        return tuple(map(visit,t))
    return visit(b)

def tasks(a,b,mode='comparison'):
    """Quotient by simultaneous reversal. Keep one representative with left root unswapped."""
    n=len(core.layout(a))
    if not 6<=n<=9 or len(core.layout(b))!=n:raise ValueError('Unmatched sizes')
    prefix=core.digest(core.expr(a)+' | '+core.expr(b))[:24]
    for i in range(1<<(n-2)):
        t=reduce_right(b,core.layout(a,i))
        yield dict(id=prefix+'-'+str(i),n=n,mode=mode,
                   messages=[core.message('user',build.encode(t,mode))])

def shortlist(a,b,masks):
    """Only score predicted order pairs and their simultaneous reversals."""
    m=len(core.layout(a))-1
    full=(1<<m)-1
    if len(masks)!=1<<(m-1):raise ValueError('Missing left assignment')
    best=[None]*4
    for i,mask in enumerate(masks):
        j=build.parse(mask,m)
        x=core.layout(a,i); y=core.layout(b,j)
        cost=core.count(x,y)
        for flip in (0,full):
            left=i^flip
            index=left&3
            candidate=(cost,left|((j^flip)<<m))
            if best[index] is None or candidate<best[index]:
                best[index]=candidate
    return best

def compile_answer(a,b,x,y,best):
    """The extrema from model proposals are upper bounds until checked by an external verifier."""
    m=len(x)-1
    start=core.orientation(a,x)|(core.orientation(b,y)<<m)
    def cost(z):return core.count(*core.decode(a,b,z))
    bound=[p[0] for p in best]
    for j,(val,idx) in enumerate(best):
        if cost(idx)!=val or idx&3!=j:raise ValueError('Invalid proposed witness')
    c=cost(start)
    # An existing candidate is itself a legal witness. It and its reverse are eligible.
    for s in (start,start^((1<<(2*m))-1)):
        bound[s&3]=min(bound[s&3],c)
    deltas=[cost(start^(1<<j))-c for j in range(2*m)]
    moves=[]
    if c==min(bound):verdict='KEEP '+str(c)
    else:
        val,target=min(best)
        z=start
        for j in range(2*m):
            if ((z^target)>>j)&1:
                w=z^(1<<j)
                moves.append(core.spelling(j,m)+':'+str(cost(w)-cost(z)))
                z=w
        assert z==target and cost(z)==val
        verdict='FIX '+str(val)+' '+' '.join(core.decode(a,b,target))
    return '\n'.join(['CERTIFICATE:',f'C0: {c}','DL: '+core.vector(deltas[:m]),'DR: '+core.vector(deltas[m:]),
                      'BOUND: '+core.vector(bound),'PATH: '+(' '.join(moves) or '-'),'VERDICT: '+verdict])
