"""An explicitly selected counterexample slice, complementary to the unfiltered primary test."""
import random, statistics
from functools import lru_cache
import audit, build, core, generate

def counterexamples(seed=891559):
    avoid={k['id'] for k in build.cases('test')}
    for n in (8,9):
        r=random.Random(f'discordant/{seed}/{n}')
        got=0
        for _ in range(100000):
            labels=list(range(n))
            r.shuffle(labels)
            t=generate.draw(r.choice(build.pools(n)['test']),labels,r)
            name=core.digest(core.expr(t))[:24]
            if name in avoid:continue
            proposed=sum((statistics.median(a)>statistics.median(b))<<j for j,(a,b) in enumerate(build.rows(t)))
            ds=build.stats(t)
            if not any(v!=0 and (v<0)!=bool(proposed>>j&1) for j,v in enumerate(ds)):continue
            best,correct,costs=audit.key(t)
            assert costs[proposed]>best
            avoid.add(name)
            yield dict(tree=t,id=name,n=n,mask=correct,tie=ds.count(0),shape=core.shape(t))
            got+=1
            if got==48:break
        if got!=48:raise ValueError('Insufficient discordant examples')

def prompts():
    return [dict(id=k['id']+'-'+mode,n=k['n'],mode=mode,messages=[core.message('user',build.encode(k['tree'],mode))])
        for k in counterexamples() for mode in build.MODES]

if __name__=='__main__':
    import json
    ks=list(counterexamples())
    print(len(ks),len({k['shape'] for k in ks}),{k:v['optimal'] for k,v in audit.baseline(ks).items()})
