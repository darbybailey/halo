"""Shape-complete 11- and 12-leaf transfer. Count every layout and preserve the pairing."""
import ast,sys,hashlib,json,itertools,statistics,collections,random
from archive import HERE,unpack,encode,core,build,digest,line
from witness import orders,truth
D=HERE/'transfer658'
def canonical(t):
    return str(t) if type(t)==int else '('+','.join(sorted(map(canonical,t)))+')'
def swapped(t,i,x,y):
    if type(t)==int:return (2*i+1-t if x and t in (i,i+1) else t),{t}
    (a,p),(b,q)=[swapped(k,i,x,y) for k in t]
    exchange=y and i in p|q and i+1 in p|q and ((i in p)!=(i+1 in p))
    return ((b,a) if exchange else (a,b)),p|q
def direct(t):
    # Exhaust legal orders and count inversions using a bitset of earlier ranks.
    costs=[]
    for p in orders(t):
        total=prefix=0
        for i in p:
            total+=(prefix>>i).bit_count()
            prefix|=1<<i
        costs.append(total)
    return costs
def panel(index):
    paths=D/'trees.jsonl'
    assert digest(paths.read_bytes())==index['trees_sha256']
    rows=list(map(json.loads,paths.read_text().splitlines()))
    assert len(rows)==len(set(k['id'] for k in rows))==2468
    h=hashlib.sha256();shapes=collections.Counter();groups=collections.Counter()
    cpu=collections.defaultdict(collections.Counter)
    seen=set();legal_count=0
    for pos,k in enumerate(rows):
        t=ast.literal_eval(k['tree'])
        n=k['n']
        sig=canonical(t)
        assert sorted(orders(t)[0])==list(range(n)) and core.shape(t)==k['shape']
        assert digest(('transfer658/'+k['tree']).encode())[:24]==k['id']
        for mode in ['comparison','rank']:h.update(line(encode(k,t,mode)))
        f,_=truth(t)
        cost=direct(t);best=min(cost);mask=cost.index(best)
        assert len(cost)==1<<(n-1)
        assert mask==sum((w<0)<<j for j,w in enumerate(f))
        assert all(c-best==sum(abs(w) for j,w in enumerate(f) if (b^mask)>>j&1) for b,c in enumerate(cost))
        legal_count+=len(cost)
        k.update(fields=f,mask=mask,best=best)
        if k['kind']=='ordinary':
            assert sig not in seen
            seen.add(sig);shapes[n,k['shape']]+=1
            for rule in ['mean','median','mixed','exact']:
                bits=0
                for j,(a,b) in enumerate(build.rows(t)):
                    x=sum(a)*len(b)-sum(b)*len(a)
                    y=statistics.median(a)-statistics.median(b)
                    z=sum(1 if u>v else -1 for u in a for v in b)
                    val={'mean':x,'median':y,'mixed':x if x*y>0 else z,'exact':z}[rule]
                    bits|=int(val>0)<<j
                loss=cost[bits]-best
                cpu[f'{n}/{rule}'].update(dict(optimal=int(loss==0),excess=loss,n=1))
        else:
            u=k['variant'];s=rows[pos-u];rank=k['rank'];j=k['focal']
            assert s['group']==k['group'] and s['variant']==0 and s['n']==n
            assert swapped(ast.literal_eval(s['tree']),rank,u&1,u&2)[0]==t
            if u<2:
                assert sig not in seen
                seen.add(sig)
            if u==1:
                a,b=s['fields'][j],f[j]
                assert abs(b-a)==2 and sum(x!=y for x,y in zip(f,s['fields']))==1
                kind='tie' if a*b==0 else 'switch' if a*b<0 else 'stable'
                assert s['kind']==kind==k['kind']
                groups[n,kind,b-a]+=1
            if u>=2:assert f[j]==-rows[pos-2]['fields'][j]
            assert k['kind']==s['kind']
    assert collections.Counter(t[0] for t in shapes)=={11:207,12:451} and set(shapes.values())=={2}
    assert len(groups)==12 and set(groups.values())=={24}
    assert h.hexdigest()==index['prompt_sha256']['all']
    return rows,dict(cpu),legal_count
def scores(rows,answers):
    sums=collections.defaultdict(collections.Counter)
    tests={}
    for i,(k,m) in enumerate(zip(rows,answers,strict=True)):
        z=k['mask']^m
        loss=sum(abs(x) for j,x in enumerate(k['fields']) if z>>j&1)
        tests[i]=int(loss==0)
        u=sums[f"{k['n']}/{k['kind']}"]
        u.update(dict(optimal=int(loss==0),canonical=int(z==0),n=1,excess=loss))
        if k['kind']!='ordinary' and k['variant']==3:
            assert rows[i-3]['variant']==0 and rows[i-3]['group']==k['group']
            hit=all(not ((rows[v]['mask']^answers[v])>>rows[v]['focal']&1) for v in range(i-3,i+1))
            u.update(dict(quartets=1,focal_all4=int(hit),optimal_all4=int(all(tests[v] for v in range(i-3,i+1)))))
    return dict(sums),[tests[i] for i,r in enumerate(rows) if r['kind']=='ordinary']
def contrasts(rows,hits):
    out={}
    ordinary=[r for r in rows if r['kind']=='ordinary']
    for cell in ('01','11'):
        def bycell(code):
            return [v for k,v in hits.items() if k.startswith(code+'-s') and k.endswith('/rank')]
        x,y=bycell(cell),bycell('00')
        assert len(x)==len(y)==9
        clusters={11:collections.defaultdict(list),12:collections.defaultdict(list)}
        for r,a,b in zip(ordinary,zip(*x),zip(*y),strict=True):
            clusters[r['n']][r['shape']].append(sum(a)-sum(b))
        p,q=[[sum(s) for s in by.values()] for by in clusters.values()]
        assert len(p)==207 and len(q)==451
        weights=lambda l,r:(sum(l)/len(l)+sum(r)/len(r))*50/18
        rng=random.Random(6581214)
        draws=sorted(weights(rng.choices(p,k=len(p)),rng.choices(q,k=len(q))) for _ in range(10000))
        out[cell]=dict(pp=weights(p,q),interval95_pp=[draws[249],draws[9749]],by_size_pp=[100*sum(u)/len(u)/18 for u in (p,q)])
    return out
def main():
    index=json.loads((D/'index.json').read_text())
    rows,cpu,total=panel(index)
    if sys.argv[1:]==['--inputs']:
        print('Checked',total,'legal layouts over',len(rows),'trees.');print(cpu);return
    assert len(index['files'])==42 and len({r['app_sha256'] for r in index['receipts'].values()})==14
    records={};hits={}
    for key in sorted(index['files']):
        masks=unpack(D,index,key,rows)
        for mode,answers in zip(('comparison','rank'),zip(*masks,strict=True)):
            records[key+'/'+mode],hits[key+'/'+mode]=scores(rows,answers)
    assert sum(v['n'] for row in records.values() for v in row.values())==207312
    data=dict(contrasts=contrasts(rows,hits),cpu=cpu,layouts=total,records=records)
    if sys.argv[1:]==['--json']:print(json.dumps(data,sort_keys=True,indent=2));return
    assert data==json.loads((D/'results.json').read_text())
    print('PASS. All 207,312 model responses, quartet operations and shape contrasts agree.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
