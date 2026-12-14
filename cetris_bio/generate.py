"""Deterministic construction. Runs use bounded candidate searches and exact filters."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import random
from core import (TASK, digest, dumps, shape, topology, partition, layout, decode, solve,
                  trace, prompt, message, write, expr, count)

SEED = 223813
QUOTAS = {'train':(312,312,313,313),'dev':(20,20,20,20),
          'test':(32,32,32,32),'rollout':(48,48,48,48),'fresh':(8,8,8,8),'challenge':(8,8,8,8)}

@lru_cache(None)
def shapes(n):
    if n==1:
        return (0,)
    return tuple((a,b) for k in range(1,n//2+1) for a in shapes(k) for b in shapes(n-k)
                 if 2*k<n or shape(a)<=shape(b))

def draw(t, labels, rng):
    if isinstance(t,int):
        return labels.pop()
    a,b = draw(t[0],labels,rng), draw(t[1],labels,rng)
    return (a,b) if rng.getrandbits(1) else (b,a)

def canonical_orders(t):
    if isinstance(t,int):
        return [str(t)]
    u,v = sorted(t,key=shape)
    same = shape(u)==shape(v)
    return [s for x,y in product(canonical_orders(u),canonical_orders(v))
            for s in ((x+y,y+x) if same else (x+y,))]

def relabel(t,perm):
    if isinstance(t,int):
        return str(perm.index(str(t)))
    return '('+''.join(sorted(relabel(q,perm) for q in t))+')'

def isotype(a,b):
    """Canonical pair up to relabeling, sibling exchange, swapping sides."""
    if shape(a)>shape(b):
        a,b=b,a
    codes=[relabel(b,order) for order in canonical_orders(a)]
    if shape(a)==shape(b):
        codes.extend(relabel(a,order) for order in canonical_orders(b))
    return digest(shape(a)+'/'+min(codes))

def family_shapes(n,bucket):
    reps = sorted(shapes(n),key=shape)
    return [(a,b) for i,a in enumerate(reps) for b in reps[i:] if partition(topology(a,b))==bucket]

def choose_bad(n, costs, opt, kind, rng):
    """Distinguish Hamming distance to ALL optima from a path to one witness."""
    m=2*(n-1)
    if kind=='near':
        choices=sorted({v^(1<<j) for v in opt for j in range(m)
                        if costs[v^(1<<j)]==costs[v]+1})
        if choices:
            src=rng.choice(choices)
            return src,rng.choice([v for v in opt if (v^src).bit_count()==1])
        return None
    k = costs[opt[0]]
    for _ in range(60):
        want = rng.choice((2,2,3,3,4))
        src = rng.choice(opt)
        for j in rng.sample(range(m),want):
            src ^= 1<<j
        if not 2<=costs[src]-k<=5:
            continue
        dist = min((src^v).bit_count() for v in opt)
        if dist<2:
            continue
        if kind=='trap' and any(costs[src^(1<<j)]<costs[src] for j in range(m)):
            continue
        return src,rng.choice([v for v in opt if (src^v).bit_count()==dist])
    return None

def build(seed=SEED, splits=('train','dev','test','rollout','challenge'), forbidden=()):
    used=set(forbidden)
    results=defaultdict(list)
    for split in splits:
        for n,num in enumerate(QUOTAS[split],6):
            rng=random.Random(f'cetris-v2:{seed}:{split}:{n}')
            bucket={'fresh':'test','challenge':'test','rollout':'train'}.get(split,split)
            pool=family_shapes(n,bucket)
            # 50% of bad candidates have a +1 crossing, one-flip repair.
            near=0 if split=="challenge" else (num+(n%2))//2
            traps=num if split=="challenge" else num//5
            wanted=Counter(near=near,trap=traps,multi=num-near-traps)
            zeros=0
            for attempt in range(24000):
                if not sum(wanted.values()):
                    break
                u,v=rng.choice(pool)
                if rng.getrandbits(1):
                    u,v=v,u
                labels=list(range(n));rng.shuffle(labels)
                a=draw(u,labels,rng)
                labels=list(range(n));rng.shuffle(labels)
                b=draw(v,labels,rng)
                key=isotype(a,b)
                if key in used:
                    continue
                costs, bounds, opt = solve(a,b)
                k=min(bounds)
                if k==0 and zeros>=num//25:
                    continue
                kinds=['near','multi']
                rng.shuffle(kinds)
                for kind in ['trap']+kinds:
                    if not wanted[kind]:
                        continue
                    bad=choose_bad(n,costs,opt,kind,rng)
                    if bad:
                        break
                else:
                    continue
                wanted[kind]-=1
                zeros+=int(k==0)
                used.add(key)
                ok = rng.choice(opt)
                for action,(src,dst) in [('KEEP',(ok,ok)),('FIX',bad)]:
                    x,y=decode(a,b,src)
                    msg=prompt(a,b,x,y)
                    result=trace(a,b,costs,bounds,src,dst)
                    results[split].append(dict(id=digest(msg)[:24],family=TASK,pair=key,group=topology(a,b),
                        n=n,a=a,b=b,x=x,y=y,action=action,k=k,c0=costs[src],bounds=bounds,
                        distance=(src^dst).bit_count(),defect='good' if action=='KEEP' else kind,
                        reference=result,messages=[message('user',msg)]))
            if sum(wanted.values()):
                raise RuntimeError(f'Insufficient unique matches for {split} n={n} {wanted}')
        random.Random('order.'+split+str(seed)).shuffle(results[split])
    return results
