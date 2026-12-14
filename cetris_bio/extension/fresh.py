"""Prospective item check of the three-fit decision on earlier held-out shapes."""
from fresh_design import panel
from archive import HERE, line, digest, unpack,build
from shift import losses
import json,statistics,random,collections,sys
D=HERE/'fresh'
def baseline(t,name):
    bits=0
    for j,(a,b) in enumerate(build.rows(t)):
        mean=sum(a)*len(b)-sum(b)*len(a)
        median=statistics.median(a)-statistics.median(b)
        exact=sum(1 if x>y else -1 for x in a for y in b)
        field={'median':median,'mean':mean,'mixed':mean if mean*median>0 else exact,'exact':exact}[name]
        bits|=int(field>0)<<j
    return bits
def aggregate(answers,costs):
    score=collections.defaultdict(collections.Counter)
    for i,masked in enumerate(answers):
        for m in masked:
            x=costs[i][m]
            for key in ['all',str(i//96+6)]:
                score[key].update(n=1,optimal=int(x==0),excess=x,canonical=int(costs[i].index(0)==m))
    return dict(score)
def main():
    keys,qs=panel();trees=[k['tree'] for k in keys];c=[losses(t) for t in trees]
    layouts=sum(map(len,c))
    assert layouts==46080
    rules={rule:[[baseline(t,rule)] for t in trees] for rule in ('median','mean','mixed','exact')}
    cpu={name:aggregate(v,c) for name,v in rules.items()}
    assert cpu['exact']['all']['optimal']==384
    if sys.argv[1:]==['--control']:
        print('Verified',layouts,'legal layouts and',len(trees),'fresh trees.');return
    meta=json.loads((D/'index.json').read_text())
    assert meta['prompt_sha256']==digest(b''.join(map(line,qs)))
    models=['base','orient14']+[f'{a}-s{j}' for a in ('00','01') for j in (42,73,109)]
    assert set(meta['receipts'])==set(models) and len({x['app_sha256'] for x in meta['receipts'].values()})==8
    masks={k:unpack(D,meta,k,keys) for k in meta['files']}
    seeds=(42,43,44)
    assert set(masks)=={a+'-'+str(seed) for a in models for seed in seeds}
    sums={};by_seed={};delta=collections.defaultdict(list);paired=collections.Counter()
    for mid,mode in enumerate(('comparison','rank')):
        m={a:[[masks[a+'-'+str(seed)][j][mid] for seed in seeds] for j in range(384)] for a in models}
        for cell in ('00','01'):
            fits=[m[f'{cell}-s{z}'] for z in (42,73,109)]
            def vote(a,b,c):return (a&b)|(a&c)|(b&c)
            m[cell+'-vote']=[[vote(*v) for v in zip(*trip,strict=True)] for trip in zip(*fits,strict=True)]
            m[cell+'-mean']=[sum(trip,[]) for trip in zip(*fits,strict=True)]
        for name,arr in m.items():
            sums[name+'/'+mode]=aggregate(arr,c)
            if not name.endswith('-mean'):
                by_seed[name+'/'+mode]=[aggregate([[a[i]] for a in arr],c)['all'] for i in range(3)]
        if mid==0:
            for j,seq in enumerate(m['01-vote']):
                med=int(c[j][rules['median'][j][0]]==0)
                for v in seq:
                    good=int(c[j][v]==0)
                    paired.update(vote_only=good*(1-med),median_only=(1-good)*med,both=good*med,neither=(1-good)*(1-med))
                    delta[keys[j]['shape']].append(good-med)
    assert len(delta)==20 and sum(paired.values())==1152
    assert sum(sums[a+'/'+m]['all']['n'] for a in models for m in ['comparison','rank'])==18432
    values=[(sum(a),len(a)) for k,a in sorted(delta.items())]
    rate=lambda arr:100*sum(x for x,y in arr)/sum(y for x,y in arr)
    rng=random.Random(384986)
    draws=sorted(rate(rng.choices(values,k=20)) for _ in range(10000))
    primary=dict(pp=rate(values),interval95_pp=[draws[249],draws[9749]],paired=dict(paired))
    report=dict(cpu=cpu,models=sums,by_seed=by_seed,primary=primary,layouts=layouts)
    if sys.argv[1:]==['--json']:print(json.dumps(report,sort_keys=True,indent=2));return
    assert report==json.loads((D/'results.json').read_text())
    print('PASS. All 18,432 answers and their majority votes checked against 46,080 legal layouts.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    main()
