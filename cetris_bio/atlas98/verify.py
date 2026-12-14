"""Offline Atlas98 recount. No inference dependencies. Suitable for a clean checkout."""
import json,ast,itertools,statistics,hashlib,random,sys,collections
from pathlib import Path
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:[json.loads(k) for k in p.read_text().splitlines()]
def layouts(t):
    if type(t)==int:return [(t,)]
    x,y=map(layouts,t)
    return [a+b for b in y for a in x]+[b+a for b in y for a in x]
def shape(t):
    return '.' if type(t)==int else '('+''.join(sorted(map(shape,t)))+')'
def canon(t):
    return str(t) if type(t)==int else '('+','.join(sorted(map(canon,t)))+')'
def count(a):
    return sum(i>j for i,j in itertools.combinations(a,2))
def deterministic(t,name):
    if type(t)==int:return (t,)
    a,b=(deterministic(k,name) for k in t)
    x=sum(a)*len(b)-sum(b)*len(a)
    y=statistics.median(a)-statistics.median(b)
    z=sum(1 if i>j else -1 for i in a for j in b)
    d={'mean':x,'median':y,'mixed':x if x*y>0 else z,'exact':z}[name]
    return b+a if d>0 else a+b
def symbol(n):
    return sum( (k=='F')<<i for i,k in enumerate(n.split()))
def check_panel(panel,meta):
    assert len(panel)==588 and len({r['id'] for r in panel})==588
    assert [r['pop'] for r in panel]==['ordinary']*392+['joint_miss']*196
    trees=[ast.literal_eval(k['tree']) for k in panel]
    assert len(set(map(canon,trees)))==588
    assert len(set(map(shape,trees[:392])))==98
    assert set(collections.Counter(map(shape,trees[:392])).values())=={4}
    cpu=collections.defaultdict(collections.Counter)
    costs=[]
    lookup=sorted(set(map(shape,trees)))
    # Use the release encoder only for hashing the model inputs, not for scoring.
    sys.path.insert(0,str(D.parent/'experiments/orient14'))
    import build,core
    prompts=hashlib.sha256()
    for r,t in zip(panel,trees):
        assert lookup.index(shape(t))==r['shape']
        uid=hashlib.sha256(('atlas98/v1/'+r['tree']).encode()).hexdigest()[:24]
        assert uid==r['id']
        for m in ('comparison','rank'):
            prompts.update((core.dumps(dict(id=uid+'-'+m,n=10,mode=m,messages=[core.message('user',build.encode(t,m))]))+'\n').encode())
        legal=layouts(t)
        assert len(legal)==len(set(legal))==512 and sorted(legal[0])==list(range(10))
        raw=list(map(count,legal));lo=min(raw)
        costs.append([v-lo for v in raw])
        for name in ('median','mean','mixed','exact'):
            out=deterministic(t,name)
            assert out in legal
            loss=count(out)-lo
            cpu[(r['pop'],name)].update(dict(optimal=int(loss==0),n=1,excess=loss))
            assert name!='exact' or loss==0
            assert name!='mixed' or r['pop']!='joint_miss' or loss>0
    assert prompts.hexdigest()==meta['prompt_sha256']
    return costs,{'/'.join(k):dict(v) for k,v in cpu.items()}
def interval(val,group):
    cluster=collections.defaultdict(list)
    for x,g in zip(val,group,strict=True):cluster[g].append(x)
    agg=[(sum(a),len(a)) for g,a in sorted(cluster.items())]
    def ratio(pairs):return 100*sum(v for v,n in pairs)/sum(n for v,n in pairs)
    rng=random.Random(981214)
    distribution=sorted(ratio(rng.choices(agg,k=len(agg))) for _ in range(10000))
    return dict(points=ratio(agg),interval=[distribution[249],distribution[9749]],groups=len(agg))
def main():
    assert __debug__
    meta=json.loads((D/'evidence.json').read_text())
    assert sha(D/'trees.jsonl')==meta['trees_sha256']
    panel=read(D/'trees.jsonl')
    costs,cpu=check_panel(panel,meta)
    fits=[c+'-s'+str(i) for c in ('00','01','10','11') for i in (42,73,109)]
    models=['base','orient14']+fits
    names={f'{a}-{b}.jsonl' for a in models for b in (42,43,44)}
    assert set(meta['files'])==names=={p.name for p in (D/'outputs').glob('*.jsonl')}
    assert len(set(k['app_sha256'] for k in meta['workers'].values()))==13
    assert len(set(k['weights'] for k in meta['adapters'].values()))==12
    assert len(set(k['training'] for k in meta['adapters'].values()))==4
    metrics={};byfit=collections.defaultdict(collections.Counter);trial=collections.defaultdict(list)
    for f,h in sorted(meta['files'].items()):
        model,seed=f.rsplit('-',1)
        cell=model.split('-')[0]
        src=D/'outputs'/f
        assert sha(src)==h
        results=read(src)
        assert len(results)==1176
        for off,mode in enumerate(['comparison','rank']):
            for pop,start,stop in [('ordinary',0,392),('joint_miss',392,588)]:
                c=collections.Counter(n=stop-start,optimal=0,excess=0,canonical=0);hits=[]
                for i in range(start,stop):
                    v=results[2*i+off]
                    assert v['id']==panel[i]['id']+'-'+mode
                    x=v['output'].split()
                    assert len(x)==9 and set(x)<={'K','F'}
                    m=symbol(v['output']);loss=costs[i][m]
                    hits.append(int(loss==0))
                    c['excess']+=loss
                    c['optimal']+=int(loss==0)
                    c['canonical']+=int(costs[i].index(0)==m)
                label='fit' if model in fits else model
                metrics['/'.join((model,mode,pop,f'{label}-mask-{seed}'))]=dict(c)
                byfit[(pop,mode,cell,model)].update(c)
                trial[(pop,mode,cell)].append(hits)
    contrasts={};summaries={}
    for pop,start,stop in [('ordinary',0,392),('joint_miss',392,588)]:
        for mode,chosen in [('rank','11'),('comparison','10')]:
            def avg(cell):
                mat=trial[(pop,mode,cell)]
                assert len(mat)==9
                return list(map(statistics.mean,zip(*mat,strict=True)))
            a,b=avg(chosen),avg('00')
            contrasts[pop+'/'+mode]=interval([x-y for x,y in zip(a,b,strict=True)],[k['shape'] for k in panel[start:stop]])
            for cell in ('00','01','10','11','base','orient14'):
                vals={k[3]:dict(v) for k,v in byfit.items() if k[:3]==(pop,mode,cell)}
                total=collections.Counter()
                for v in vals.values():total.update(v)
                summaries['/'.join([pop,mode,cell])]=dict(total=total,by_fit=vals)
    assert sum(c['n'] for c in metrics.values())==49392
    out=dict(contrasts=contrasts,metrics=metrics,cpu=cpu,summary=summaries)
    target=D/'results.json'
    if len(sys.argv)==2 and sys.argv[1]=='--json':print(json.dumps(out,sort_keys=True,indent=2));return
    expected=json.loads(target.read_text())
    assert expected==out
    print('PASS. All 49,392 responses, 588 trees, 301,056 legal layouts and 42 output hashes were verified.')
    print(json.dumps(contrasts,indent=2))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without optimization')
    main()
