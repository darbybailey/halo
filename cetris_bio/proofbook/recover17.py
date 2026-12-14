# SPDX-License-Identifier: 0BSD
"""Recover actual layouts from zero-one frontier tables at the attainable score."""
from functools import lru_cache
import numpy as np
from itertools import product
from pathlib import Path
from verify import kernel
import json
def solve(line):
    _,l,r,*end=line.split()
    rows=end[:end.index('R')]
    n=sum(q.count('1') for q in rows)
    assert n==17 and set(''.join(rows))==set('01')
    def parse(s):
        it=iter(s);k=iter(range(100))
        def node():
            c=next(it)
            if c!='(':return next(k)
            a,b=node(),node()
            assert next(it)==')'
            return a,b
        return node()
    def graft(t,a):
        if isinstance(t,int):return a[t]
        return tuple(graft(k,a) for k in t)
    def leaves(t):
        if type(t)==int:return [t]
        return leaves(t[0])+leaves(t[1])
    def orders(t):
        if type(t)==int:return [[t]]
        return [a+b for p,q in product(orders(t[0]),orders(t[1]))for a,b in [(p,q),(q,p)]]
    L,R=parse(l),parse(r)
    edges=[(i,j)for i,row in enumerate(rows)for j,c in enumerate(row) if c=='1']
    left=[[k for k,e in enumerate(edges)if e[0]==i]for i in range(len(rows))]
    right=[[k for k,e in enumerate(edges)if e[1]==j]for j in range(len(rows[0]))]
    lo=orders(L);lo=lo[:len(lo)//2]
    ro=orders(R);ro=ro[:len(ro)//2]
    def profiles(items,other,side):
        @lru_cache(None)
        def enum(s):
            if len(s)==1:return {tuple([0]*len(other)):s[0]}
            out={}
            for mask in range(1,1<<(len(s)-1)):
                a=tuple(v for i,v in enumerate(s)if mask>>i&1)
                b=tuple(v for v in s if v not in a)
                cost=[abs(sum(1 if p.index(edges[i][side])<p.index(edges[j][side])else -1 for i in a for j in b))for p in other]
                for x,t in enum(a).items():
                    for y,u in enum(b).items():out[tuple(v+w+k for v,w,k in zip(x,y,cost))]=(t,u)
            return out
        return enum(tuple(items))
    a=[profiles(q,ro,1)for q in left]
    b=[profiles(q,lo,0)for q in right]
    def P(p,q):
        return abs(sum((1 if p.index(i)<p.index(k)else -1)*(1 if q.index(j)<q.index(z)else -1)for t,(i,j) in enumerate(edges)for k,z in edges[:t]if i!=k and j!=z))
    upper=np.array([[P(p,q)for q in ro]for p in lo])
    def combine(parts):
        d={tuple([0]*len(next(iter(parts[0])))):[]}
        for part in parts:
            d={tuple(i+j for i,j in zip(u,v)):x+[y]for u,x in d.items()for v,y in part.items()}
        return d
    A=combine(a);order=sorted(range(len(b)),key=lambda i:len(b[i]))
    B=[np.array(list(b[i])) for i in order]
    def find(j,cap):
        if j==len(B):return []
        lim=cap-sum((q.min(axis=0) for q in B[j+1:]),start=0)
        if np.any(lim<0):return None
        for idx in np.where(np.all(B[j]<=lim,axis=1))[0]:
            v=B[j][idx];res=find(j+1,cap-v)
            if res!=None:return [b[order[j]][tuple(v)]]+res
    for u,x in sorted(A.items(),key=lambda e:sum(e[0])):
        y=find(0,32-(upper+np.array(u)).max(axis=1))
        if y is not None:
            t=[graft(L,x),graft(R,[y[order.index(i)]for i in range(len(y))])]
            z=kernel(*t,[1]*n)
            assert z['optimum']==52
            return dict(trees=t,certificate=z,method='split profile reconstruction')
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Enable assertions")
    lines=[s for s in Path('possible17.log').read_text().splitlines()if s.startswith('M ')]
    for l in sorted(lines,key=lambda q:max(int(k) for k in q.split()[2] if k.isdigit())):
        print(l,flush=True);ans=solve(l)
        if ans:
            record=json.loads(Path('evidence.json').read_text())[14]
            assert record['leaves']==17
            assert json.loads(json.dumps(ans['trees']))==record['trees']
            print('Recovered the 17-leaf pair with minimum 52.',flush=True)
            break
    else:
        raise ValueError('No reconstruction found')
