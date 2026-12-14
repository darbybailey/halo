"""Reconstruct the four deterministic training sets outside the repository."""
from pathlib import Path
import sys,json,hashlib,random,statistics
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'experiments/orient14'))
import build,core,generate,replay
def modify(t,i,swap,exchange):
    """Rank adjacency changes one comparison. Exchanging the comparator's two blocks negates its field."""
    if isinstance(t,int):return 2*i+1-t if swap and t in (i,i+1) else t
    a,b=(modify(k,i,swap,exchange) for k in t)
    if exchange and any(str(i) in core.layout(c) and str(i+1) in core.layout(d) for c,d in ((a,b),(b,a))):
        return (b,a)
    return (a,b)
def matrices(t,i):
    fields=build.stats(t)
    node,=[j for j,(a,b) in enumerate(build.rows(t)) if (i in a and i+1 in b) or (i+1 in a and i in b)]
    return fields,node
def wrong(t):
    return any(z and (z<0)!=(statistics.median(a)>statistics.median(b))
               for z,(a,b) in zip(build.stats(t),build.rows(t)))
def trainings(n,target,pair):
    rng=random.Random('factor18/'+str(n))
    acc=[];seen=set()
    for j in range(100000):
        labels=list(range(n));rng.shuffle(labels)
        t=generate.draw(rng.choice(build.pools(n)['train']),labels,rng)
        if t in seen:continue
        i=rng.randrange(n-1)
        u=modify(t,i,1,0)
        if u in seen:continue
        f,z=matrices(t,i); a,b=build.rows(t)[z]
        if len(a)*len(b)<3:continue
        if target and len(acc)<128:
            if n>=8:
                if not wrong(t):continue
            elif abs(f[z])>1 or abs(matrices(u,i)[0][z])>2:continue
        acc.append(t);seen.add(t)
        if pair:acc.append(u);seen.add(u)
        if len(acc)==256:break
    assert len(seen)==len(acc)==256,(len(acc),n,target,pair)
    return acc

def make_data(target,pair):
    records=[];diag={}
    for n in range(6,10):
        ts=trainings(n,target,pair)
        assert all(core.shape(t) in set(map(core.shape,build.pools(n)['train'])) for t in ts)
        diag[n]=dict(median_errors=sum(wrong(t) for t in ts),shapes=len({core.shape(t) for t in ts}),ties=sum(build.stats(t).count(0) for t in ts))
        for t in ts:
            best,mask=build.optimal(t)
            assert mask==sum((x<0)<<j for j,x in enumerate(build.stats(t)))
            for mode in build.MODES:
                records.append(dict(messages=[core.message('user',build.encode(t,mode)),core.message('assistant',build.symbols(mask,n-1))]))
    r=random.Random(build.SEED)
    records.extend(dict(messages=q['messages']) for q in r.sample(replay.rehearsal(),256))
    r.shuffle(records)
    assert len(records)==len({r['messages'][0]['content'] for r in records})==2304
    return records,diag


def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False,parents=True)
    meta=json.loads((ROOT/'evidence.json').read_text())
    for cell in ('00','01','10','11'):
        data,stats=make_data(*map(int,cell))
        dest=d/('train'+cell+'.jsonl')
        core.write(dest,data)
        check=hashlib.sha256(dest.read_bytes()).hexdigest()
        for seed in [42,73,109]:assert check==meta['adapters'][f'{cell}-s{seed}']['training']
        print(cell,len(data),check)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
