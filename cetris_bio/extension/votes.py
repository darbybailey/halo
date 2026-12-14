"""Exploratory three-fit vote. All fits in each cell contribute on every tree in all ordinary panels."""
import sys,json,ast,collections,statistics,random,hashlib
from archive import HERE as D,unpack,build
from shift_design import panel
def records(p):return [json.loads(x) for x in p.read_text().splitlines()]
def read(p):return json.loads(p.read_text())
def collect():
    keys,qs=panel()
    shift=D/'shift';i=read(shift/'index.json')
    s={k:unpack(shift,i,k,keys)[:384] for k in sorted(i['files'])}
    a=D.parent/'atlas98'
    atlas=records(a/'trees.jsonl')
    meta=read(a/'evidence.json')
    z={}
    for key in s:
        path=a/'outputs'/(key+'.jsonl')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['files'][path.name]
        out=records(path); assert len(out)==1176
        arrays=[]
        for j,q in enumerate(atlas):
            masks=[]
            for v,mode in enumerate(('comparison','rank')):
                p=out[2*j+v]
                assert p['id']==q['id']+'-'+mode
                masks.append(build.parse(p['output'],9))
            arrays.append(tuple(masks))
        z[key]=arrays[:392]
    t=D/'transfer658';u=read(t/'index.json')
    transfer=records(t/'trees.jsonl')
    indices=[j for j,q in enumerate(transfer) if q['kind']=='ordinary']
    assert len(indices)==1316
    assert set(s)==set(u['files']) and len(s)==42
    r={}
    for key in s:
        result=unpack(t,u,key,transfer)
        r[key]=[result[j] for j in indices]
    transfer=[transfer[j] for j in indices]
    assert [q['n'] for q in transfer]==[11]*414+[12]*902
    for name,rows,outputs in [('6–9',keys[:384],s),('10',atlas[:392],z),('11',transfer[:414],{k:v[:414] for k,v in r.items()}),('12',transfer[414:1316],{k:v[414:] for k,v in r.items()})]:
        trees=[ast.literal_eval(p['tree']) if type(p['tree'])==str else p['tree'] for p in rows]
        yield name,rows,trees,outputs
def main():
    counts={};intervals={}
    for panel_name,rows,trees,data in collect():
        margins=[];median=[]
        for t in trees:
            fields=build.stats(t);margins.append(fields)
            median.append(sum((statistics.median(a)>statistics.median(b))<<i for i,(a,b) in enumerate(build.rows(t))))
        def evaluate(m,i):
            delta=sum(abs(f) for j,f in enumerate(margins[i]) if (m>>j&1)!=(f<0))
            return (int(delta==0),delta)
        meds=[evaluate(m,i) for i,m in enumerate(median)]
        for mi,mode in enumerate(('signs','ranks')):
            for cell in ('00','01','10','11'):
                key='/'.join([panel_name,mode,cell])
                totals=collections.Counter();cluster=collections.defaultdict(list)
                for seed in (42,43,44):
                    group=[data[f'{cell}-s{fit}-{seed}'] for fit in (42,73,109)]
                    for i,(a,b,c) in enumerate(zip(*group,strict=True)):
                        masks=[x[mi] for x in (a,b,c)]
                        v,w,z=masks
                        vote=(v&w)|(w&z)|(z&v)
                        assert vote==sum((sum((j>>k)&1 for j in masks)>=2)<<k for k in range(len(margins[i])))
                        hit,loss=evaluate(vote,i)
                        mh,ml=meds[i]
                        singles=[evaluate(mask,i)[0] for mask in masks]
                        totals.update(n=1,hit=hit,excess=loss,median=mh,median_excess=ml,
                                      vote_only=hit*(1-mh),median_only=mh*(1-hit),individual=sum(singles))
                        cluster[rows[i]['shape']].append(hit-mh)
                assert totals['vote_only']-totals['median_only']==totals['hit']-totals['median']
                assert totals['n']==3*len(rows)
                counts[key]=dict(totals)
                if panel_name=='6–9' and mode=='signs':
                    assert len(cluster)==20
                    agg=[(sum(a),len(a)) for k,a in sorted(cluster.items())]
                    def pp(a):return 100*sum(i for i,j in a)/sum(j for i,j in a)
                    rng=random.Random(7394)
                    bs=sorted(pp(rng.choices(agg,k=20)) for _ in range(10000))
                    intervals[key]=dict(pp=pp(agg),interval95_pp=[bs[249],bs[9749]])
    v=dict(counts=counts,vs_median=intervals)
    if sys.argv[1:]==['--json']:print(json.dumps(v,sort_keys=True,indent=2));return
    assert v==read(D/'votes.json')
    print('PASS. All four cells, two formats, three decoding seeds and four evaluation groups checked.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    main()
