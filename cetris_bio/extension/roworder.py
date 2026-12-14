"""Score every view against all legal layouts and pair observations on the original tree."""
from order_design import panel,VIEWS
from shift import losses
from archive import HERE,unpack,digest,line
from witness import truth
import sys,json,random,collections
D=HERE/'roworder'
def stats(keys,masks):
    scores=collections.defaultdict(collections.Counter)
    joint=collections.Counter()
    effects=[]
    for j in range(384):
        f,_=truth(keys[j]['tree'])
        nt=sum((x!=0)<<k for k,x in enumerate(f));ties=(1<<len(f))-1-nt
        c=losses(keys[j]['tree'])
        choices=masks[j::384]
        assert len(choices)==6
        orig=choices[0];asc,desc=choices[3:5]
        effects.append(int(c[asc]==0)-int(c[desc]==0))
        joint.update(n=1,optimal_all6=int(all(c[m]==0 for m in choices)),
                     same_all6=int(all(not ((m^orig)&nt) for m in choices)),
                     ties=ties.bit_count(),changed_ties=((asc^desc)&ties).bit_count(),
                     changed_nonties=((asc^desc)&nt).bit_count(),nonties=nt.bit_count(),
                     asc_only=int(c[asc]==0 and c[desc]>0),desc_only=int(c[desc]==0 and c[asc]>0))
        for i,(view,m) in enumerate(zip(VIEWS,choices,strict=True)):
            assert keys[j+384*i]['source']==keys[j]['source'] and keys[j+384*i]['view']==view
            scores[view].update(n=1,optimal=int(c[m]==0),canonical=int(c.index(0)==m),
                                same_nontied=int(not ((orig^m)&nt)),excess=c[m],
                                tie_flip=(m&ties).bit_count(),ties=ties.bit_count())
    return dict(views=dict(scores),joint=dict(joint)),effects
def paired(keys,effects):
    by=collections.defaultdict(list)
    assert len(effects)==3 and all(len(x)==384 for x in effects)
    for j,row in enumerate(zip(*effects,strict=True)):
        by[keys[j]['shape']].extend(row)
    assert len(by)==20
    data=[(sum(v),len(v)) for k,v in sorted(by.items())]
    def pp(z):return 100*sum(a for a,b in z)/sum(b for a,b in z)
    rng=random.Random(384771)
    draws=sorted(pp(rng.choices(data,k=20)) for _ in range(10000))
    return dict(pp=pp(data),interval95_pp=[draws[249],draws[9749]],shapes=20)
def main():
    keys,qs=panel()
    if sys.argv[1:]==['--control']:
        answers=[losses(k['tree']).index(0) for k in keys]
        score,effects=stats(keys,answers)
        assert not any(effects) and score['joint']['optimal_all6']==score['joint']['same_all6']==384
        print('PASS. All six views preserve the optimum.');return
    index=json.loads((D/'index.json').read_text())
    assert digest(b''.join(map(line,qs)))==index['prompt_sha256']
    roles=['base','orient14']+[f'{cell}-s{t}' for cell in ('00','01','10','11') for t in (42,73,109)]
    expected={m+'-'+str(s) for m in roles for s in ((42,43,44) if m in ('base','orient14') else (42,))}
    assert set(index['files'])==expected and set(index['receipts'])==set(roles)
    assert len({r['call_sha256'] for r in index['receipts'].values()})==14
    records={};controls={};diffs=collections.defaultdict(list)
    for key in sorted(index['files']):
        pairs=unpack(D,index,key,keys)
        model,seed=key.rsplit('-',1)
        if model in ('base','orient14'):
            ref=HERE.parent/'reports/heldout'/f'{model}-mask-{seed}.jsonl'
            old=[sum(int(v=='F')<<j for j,v in enumerate(json.loads(r)['output'].split())) for r in ref.read_text().splitlines()]
            controls[key]=old==[x for row in pairs[:384] for x in row]
            assert controls[key]==index['files'][key]['control_match']
        for fmt,masks in zip(('comparison','rank'),zip(*pairs,strict=True)):
            records[key+'/'+fmt],delta=stats(keys,masks)
            if model=='orient14':diffs[fmt].append(delta)
    contrasts={fmt:paired(keys,changes) for fmt,changes in diffs.items()}
    report=dict(controls=controls,records=records,contrasts=contrasts)
    assert sum(q['n'] for v in records.values() for q in v['views'].values())==82944
    if sys.argv[1:]==['--json']:print(json.dumps(report,sort_keys=True,indent=2));return
    assert report==json.loads((D/'results.json').read_text())
    print('PASS. 82,944 answers, six views. Original files matching',sum(controls.values()),'of',len(controls))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
