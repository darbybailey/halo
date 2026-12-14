# SPDX-License-Identifier: 0BSD
"""Check witness minima and counts, and check integrity of both sets of upper-bound logs.
Use rerun_upper.py for new runs of the upper checker. Assertions are required.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from itertools import product
def splits(t):
    ans=[]
    def walk(u):
        if isinstance(u,int):return (u,)
        a,b=map(walk,u);ans.append((a,b));return a+b
    leaves=walk(t)
    assert sorted(leaves)==list(range(len(leaves)))
    return ans
def kernel(a,b,w):
    # Crossings are a constant plus the number of violated signed constraints.
    def owners(t):
        out={}
        for k,(A,B) in enumerate(splits(t)):
            for i in A:
                for j in B:out[min(i,j),max(i,j)]=(k,1 if i<j else -1)
        return out
    left,right=owners(a),owners(b);n=len(w);m=n-1
    assert len(left)==len(right)==n*m//2
    W=[[0]*m for _ in range(m)]
    total=0
    for (i,j),(p,s) in left.items():
        q,t=right[i,j];cost=w[i]*w[j];W[p][q]+=cost*s*t;total+=cost
    active=list(range(2*m))
    # Factors have entries (minimum cost, number of minimizing assignments).
    factors=[];offset=total-sum(abs(k)for row in W for k in row)
    assert offset%2==0
    factors.append(((),{():(offset//2,1)}))
    for i,row in enumerate(W):
        for j,v in enumerate(row):
            if v:
                factors.append(((i,m+j),{(x,y):(abs(v)*int((x^y)!=(v<0)),1) for x,y in product(range(2),repeat=2)}))
    widths=[];work=0
    while active:
        def neighbors(i):return set(k for scope,data in factors if i in scope for k in scope)-{i}
        i=min(active,key=lambda j:(len(neighbors(j)),j))
        scope=tuple(sorted(neighbors(i)));widths.append(len(scope));active.remove(i)
        used=[e for e in factors if i in e[0]]
        factors=[e for e in factors if i not in e[0]]
        table={}
        for state in product(range(2),repeat=len(scope)):
            ass=dict(zip(scope,state));best=None;count=0
            for x in (0,1):
                work+=1;ass[i]=x;v=0;p=1
                for variables,entries in used:
                    t,k=entries[tuple(ass[j]for j in variables)];v+=t;p*=k
                if best is None or v<best:best=v;count=p
                elif v==best:count+=p
            table[state]=best,count
        factors.append((scope,table))
    assert all(not s for s,d in factors)
    return dict(optimum=sum(f[()][0]for s,f in factors),optima=math.prod(f[()][1]for s,f in factors),raw_pairs=4**m,
        elimination_entries=work,width=max(widths),offset=offset//2)

def main():
    if not __debug__:raise RuntimeError("Enable assertions")
    root=Path(__file__).resolve().parent
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    path=root/'evidence.json'
    if len(sys.argv)>1:assert sys.argv[1:]==[digest(path)],"Unexpected SHA-256"
    data=json.loads(path.read_text())
    assert [q['leaves']for q in data]==list(range(3,33))
    independent=json.loads((root/'enumeration.json').read_text())
    assert len(independent)==len(data)
    for q,check in zip(data,independent,strict=True):
        n=q['leaves']
        result=kernel(*q['trees'],[1]*n)
        assert result['optimum']==q['lower']==q['upper']
        assert result['optima']==q['minimizers'] and str(result['raw_pairs'])==q['layout_pairs']
        assert check == dict(n=n,left_orders_mod_reversal=2**(n-2),
                             minimum=result['optimum'],minimizers=result['optima'])
        c=q['cutoff']
        assert c==n*(n-1)//2-2*q['upper']-2
        for m,v in [('front','visits'),('plain','plain_visits')]:
            log=root/'search'/f'{m}_{n}_{c}.log'
            assert digest(log)==q[m+'_sha256']
            report=log.read_text()
            assert report.splitlines()[-1]==f"n={n} cutoff={c} exceptions=0 upper={q['upper']}"
            assert int(re.search(r'^states (\d+) memo \d+ splits \d+ hits 0 CPU',report,re.M)[1])==q[v]
            assert 'skips 0 ' in report
        print(n,result['optimum'],result['optima'])
    print("PASS. 30 witness minima and multiplicities. Enumeration record and 60 upper logs checked.")
    print("evidence.json SHA-256",digest(path))
if __name__=='__main__':main()
