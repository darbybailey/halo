"""Score complete orientation masks by legal layouts, retaining invalid generations."""
import argparse, json, hashlib, random, sys, statistics
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache

if not (Path(__file__).resolve().parent/'build.py').exists():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'orient14'))
import build, core, replay
from decode_masks import sha

@lru_cache(None)
def key(t):
    n=len(core.layout(t))
    base=''.join(str(i) for i in range(n))
    costs=tuple(core.count(base,core.layout(t,x)) for x in range(1<<(n-1)))
    m=min(costs)
    return m,costs.index(m),costs

def assess(k,answer):
    t=k['tree']
    n=k['n']
    minimum,canonical,costs=key(t)
    if canonical!=k['mask']:raise ValueError('Orientation label mismatch')
    try:
        bits=build.parse(answer,n-1)
        value=costs[bits]
    except ValueError:
        return dict(items=1,valid=0,optimal=0,canonical=0,excess_valid=0,
                    matches_non_tied=0,total_non_tied=n-1-k['tie'],baseline_excess=costs[0]-minimum)
    assert core.orientation(t,core.layout(t,bits))==bits
    margins=build.stats(t)
    agree=sum(bool(v) and ((bits^canonical)>>j)&1==0 for j,v in enumerate(margins))
    assert sum(abs(v) for j,v in enumerate(margins) if (bits^canonical)>>j&1)==value-minimum
    return dict(items=1,valid=1,optimal=int(value==minimum),canonical=int(bits==canonical),
                excess_valid=value-minimum,matches_non_tied=agree,total_non_tied=n-1-k['tie'],
                baseline_excess=costs[0]-minimum)

def collect(keys,predictions):
    expected=[(k,mode) for k in keys for mode in build.MODES]
    if len(expected)!=len(predictions):raise ValueError('Cardinality')
    entries=[]
    for (k,mode),r in zip(expected,predictions,strict=True):
        if r['id']!=k['id']+'-'+mode or not isinstance(r.get('output'),str):raise ValueError('Unexpected or missing result')
        entries.append((mode,k,assess(k,r['output'])))
    return entries

def totals(entries):
    counts=defaultdict(Counter)
    for mode,k,row in entries:
        counts[mode].update(row)
        counts[mode+'-'+str(k['n'])].update(row)
    return {s:dict(c,optimal_rate=c['optimal']/c['items'],
                   mean_valid_excess=c['excess_valid']/c['valid'] if c['valid'] else None)
            for s,c in sorted(counts.items())}

def interval(data,field='optimal'):
    groups=defaultdict(list)
    for shape,diff in data:
        groups[shape].append(diff)
    agg=[(sum(v),len(v)) for s,v in sorted(groups.items())]
    def diff(rows):return 100*sum(v for v,n in rows)/sum(n for v,n in rows)
    r=random.Random(31836)
    samples=sorted(diff(r.choices(agg,k=len(agg))) for _ in range(10000))
    return dict(delta_pp=diff(agg),bootstrap95_pp=[samples[249],samples[9749]],shape_clusters=len(groups))

def baseline(keys):
    result={}
    for policy in ('unchanged','random','first_pair','median','exact'):
        vals=[]
        for k in keys:
            t=k['tree']
            if policy=='unchanged':mask=0
            elif policy=='random':mask=random.Random('mask/'+k['id']).randrange(1<<(k['n']-1))
            elif policy=='first_pair':mask=sum((l[0]>r[0])<<i for i,(l,r) in enumerate(build.rows(t)))
            elif policy=='median':mask=sum((statistics.median(l)>statistics.median(r))<<i for i,(l,r) in enumerate(build.rows(t)))
            else:mask=k['mask']
            vals.append(('reference',k,assess(k,build.symbols(mask,k['n']-1))))
        result[policy]=totals(vals)['reference']
    return result

def control(preds):
    ref=replay.controls()
    if [p['id'] for p in preds]!=[p['id'] for p in ref]:raise ValueError('Control sample')
    c=Counter(total=len(ref))
    for k,p in zip(ref,preds,strict=True):
        ok=int(p['output'].strip()==k['reference'])
        c[k['category']]+=ok
        c['correct']+=ok
    return dict(c)

def bundle(root,split,seed=build.SEED):
    read=lambda f:json.loads((root/f).read_text())
    meta=read('inference.json')
    if (root/'finish.json').is_file():
        stamp=read('finish.json')
        assert all(sha(root/n)==h for n,h in stamp['outputs'].items())
        assert set(stamp['outputs']).issuperset(meta['runs'])
    keys=list(build.cases(split,seed))
    assert meta['model']==core.MODEL and meta['temperature']==0.2 and meta['top_p']==1.0 and meta['top_k']==0
    assert not meta['thinking'] and len(meta['adapter_sha256'])==64
    assert meta['prompt_sha256']==core.digest(''.join(core.dumps(x)+'\n' for x in build.prompts(split,seed)))
    if (root/'adapter.json').is_file():
        assert read('adapter.json')['sha256']==meta['adapter_sha256']
        assert read('adapter.json')['train_sha256']==core.digest(''.join(core.dumps(x)+'\n' for x in build.training()))
    runs={}
    raw={}
    seeds=[42] if split=='dev' else [42,43,44]
    for name,info in meta['runs'].items():
        assert sha(root/name)==info['sha256']
        arm,dec,s=name.split('.')[0].split('-')
        assert arm in ('base','orient14')
        preds=core.read(root/name)
        assert len(preds)==info['rows']
        if dec=='control':
            runs[name]=control(preds)
        elif dec in ('mask','free'):
            assert info['batch']==16
            rows=collect(keys,preds)
            runs[name]=totals(rows)
            raw[arm,dec,int(s)]=rows
        elif dec not in ('sweep','stress'):raise ValueError(dec)
    estimates={}
    for method in ('mask','free'):
        for mode in build.MODES:
            use=[s for s in seeds if ('base',method,s) in raw]
            if method=='mask':assert use==seeds
            if not use:continue
            pairs=[]
            for s in use:
                for (w,k,b),(v,q,t) in zip(raw['base',method,s],raw['orient14',method,s],strict=True):
                    assert w==v and q['id']==k['id']
                    if w==mode:pairs.append((k['shape'],t['optimal']-b['optimal']))
            estimates[method+'-'+mode]=interval(pairs)
    return dict(split=split,seed=seed,trees=len(keys),arms=runs,paired=estimates,references=baseline(keys),
                adapter_sha256=meta['adapter_sha256'],prompt_sha256=meta['prompt_sha256'])

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('predictions',type=Path)
    a.add_argument('--split',required=True,choices=['dev','test'])
    a.add_argument('--seed',type=int,default=build.SEED)
    q=a.parse_args()
    print(json.dumps(bundle(q.predictions,q.split,q.seed),indent=2,sort_keys=True))
