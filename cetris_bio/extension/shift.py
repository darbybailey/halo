"""Audit label shifts, conditioning on the same held-out shapes and original adapter."""
from shift_design import panel
from archive import HERE,unpack,digest,line
import itertools,sys,json,random,collections,statistics
from witness import orders,truth
from functools import lru_cache
D=HERE/'shift'
@lru_cache(None)
def losses(t):
    cost=[sum(x>y for x,y in itertools.combinations(o,2)) for o in orders(t)]
    b=min(cost)
    return [v-b for v in cost]
def stats(keys,mask):
    by=collections.defaultdict(collections.Counter)
    for j in range(384):
        f,_=truth(keys[j]['tree']);nonzero=sum((x!=0)<<z for z,x in enumerate(f))
        valid=nonzero.bit_count()
        for i in range(6):
            ix=384*i+j
            k=keys[ix];t=k['tree']
            assert k['source']==keys[j]['source']
            m=mask[ix];u=mask[(i//3)*1152+j];v=mask[(i%3)*384+j]
            c=losses(t)
            a=by[f"{'reversed' if k['reverse'] else 'forward'}+{k['offset']}"]
            a.update(n=1,optimal=int(c[m]==0),canonical=int(m==c.index(0)),excess=c[m],same_mask_as_unshifted=int(m==u),
                     same_nontied_as_unshifted=int(not ((m^u)&nonzero)),nontied_nodes=valid,
                     same_nontied_bits=valid-((m^u)&nonzero).bit_count())
            if i>=3:a.update(all_nonties_reversed=int(((m^v)&nonzero)==nonzero),reversed_bits=((m^v)&nonzero).bit_count())
    return dict(by)
def cluster(keys,samples):
    groups=collections.defaultdict(list)
    for j in range(384):
        groups[keys[j]['shape']].append(sum(int(losses(keys[j]['tree'])[x[j+384]]==0)-int(losses(keys[j]['tree'])[x[j]]==0) for x in samples))
    data=[(sum(c),3*len(c)) for k,c in sorted(groups.items())]
    assert len(data)==20
    def avg(seq):return 100*sum(x for x,y in seq)/sum(y for x,y in seq)
    rng=random.Random(3841214)
    simulated=sorted(avg(rng.choices(data,k=20)) for _ in range(10000))
    return dict(pp=avg(data),interval95_pp=[simulated[249],simulated[9749]],shapes=20)
def main():
    keys,rows=panel()
    ref=HERE.parent/'reports/heldout'
    assert digest(b''.join(map(line,rows[:768])))==json.loads((ref/'inference.json').read_text())['prompt_sha256']
    if sys.argv[1:]==['--control']:
        masks=[]
        for i in range(6):
            for k in keys[i*384:(i+1)*384]:
                c=losses(k['tree']);masks.append(c.index(0))
        metrics=stats(keys,masks)
        assert all(m['optimal']==m['n']==m['same_mask_as_unshifted']==384 for m in metrics.values())
        assert all(m['all_nonties_reversed']==384 for name,m in metrics.items() if name.startswith('reversed'))
        print('PASS. All correct masks stay constant under translation and reverse every non-tied decision under reflection.');return
    index=json.loads((D/'index.json').read_text())
    assert len(index['files'])==42 and len({r['call_sha256'] for r in index['receipts'].values()})==14
    assert digest(b''.join(map(line,rows)))==index['prompt_sha256']
    results={};ref_masks=collections.defaultdict(list);control={}
    for name in sorted(index['files']):
        ids=unpack(D,index,name,keys)
        arm,seed=name.rsplit('-',1)
        if arm in ['orient14','base']:
            ctr=[json.loads(s) for s in (ref/f'{arm}-mask-{seed}.jsonl').read_text().splitlines()]
            masks=[sum((v=='F')<<k for k,v in enumerate(p['output'].split())) for p in ctr]
            control[name]=[k for pair in ids[:384] for k in pair]==masks
            assert control[name]==index['files'][name]['control_match']
        for fmt,masks in zip(['comparison','rank'],zip(*ids,strict=True)):
            results[name+'/'+fmt]=stats(keys,masks)
            if arm=='orient14':ref_masks[fmt].append(masks)
    contrasts={m:cluster(keys,v) for m,v in ref_masks.items()}
    report=dict(records=results,contrasts=contrasts,controls=control)
    assert sum(v['n'] for m in results.values() for v in m.values())==193536
    if sys.argv[1:]==['--json']:print(json.dumps(report,indent=2,sort_keys=True));return
    assert report==json.loads((D/'results.json').read_text())
    print('PASS. 193,536 responses checked. Original held-out files matching',sum(control.values()),'of',len(control))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
