"""Check both directions of the twelve-leaf witness. Use integer ranks throughout."""
from archive import HERE,encode,unpack,line,digest,build,core
from pathlib import Path
import sys,json,hashlib,itertools,statistics,collections
sys.path.insert(0,str(HERE.parent/'boundary12'))
from verify12 import L,R,layouts,pairs
D=HERE/'witness'
def orders(t):
    if type(t)==int:return [(t,)]
    a,b=map(orders,t)
    return [x+y for y in b for x in a]+[y+x for y in b for x in a]
def orient(t,bits):
    def visit(q):
        if type(q)==int:return q
        a,b=map(visit,q)
        return (b,a) if next(m) else (a,b)
    m=iter((bits>>i)&1 for i in range(11))
    return visit(t)
def leaves(t):
    if type(t)==int:return (t,)
    return leaves(t[0])+leaves(t[1])
def relabel(t,p):
    if type(t)==int:return p.index(t)
    return tuple(relabel(k,p) for k in t)
def truth(t):
    def walk(q):
        if type(q)==int:return [q]
        a,b=map(walk,q)
        fields.append(sum(1 if x<y else -1 for x in a for y in b))
        if {tuple(sorted(a)),tuple(sorted(b))}=={(2,8,10),(3,5,11)}:focal.append(len(fields)-1)
        return a+b
    fields=[];focal=[]
    walk(t)
    return fields,focal
def panel(side):
    a,b=(L,R) if side=='lr' else (R,L)
    X=orders(a);Y=orders(b)
    assert set(X)==set(layouts(a)) and set(Y)==set(layouts(b)) and len(X)==len(Y)==2048
    p,q=map(lambda z:list(map(pairs,z)),(X,Y))
    costs=[[(u^v).bit_count() for v in q] for u in p]
    assert min(map(min,costs))==15 and sum(row.count(15) for row in costs)==2
    assert costs[0][0]==costs[2047][2047]==15
    rows=[];h=hashlib.sha256()
    def add(t,k,kind):
        uid=digest(('b12/1/'+side+'/'+kind+str(k)+'/'+core.expr(t)).encode())[:24]
        f,j=truth(t)
        mask=sum((v<0)<<k for k,v in enumerate(f))
        best=sum((len(x)*len(y)-abs(v))//2 for v,(x,y) in zip(f,build.rows(t),strict=True))
        row=dict(id=uid,n=12,kind=kind,rank=k,fields=f,mask=mask,best=best,focal=j)
        if kind=='presentation' or k==0:
            assert len(j)==1 and abs(f[j[0]])==1 and 0 not in f and best==15
            assert mask.bit_count()==k.bit_count() and leaves(orient(t,mask))==leaves(relabel(b,X[0]))
        else:assert best==min(costs[k])
        for mode in ('comparison','rank'):h.update(line(encode(row,t,mode)))
        rows.append(row)
    for i,x in enumerate(X):add(relabel(b,x),i,'sweep')
    for i in range(1,2048):
        u=orient(b,i)
        assert leaves(u)==Y[i]
        add(relabel(u,X[0]),i,'presentation')
    assert len(rows)==len(set(k['id'] for k in rows))==4095
    return rows,h.hexdigest(),costs
def score(rows,costs,masks):
    sw=collections.Counter();reprs=collections.Counter();groups=collections.defaultdict(collections.Counter)
    best=67
    for k,(r,m) in enumerate(zip(rows,masks,strict=True)):
        gap=sum(abs(f) for j,f in enumerate(r['fields']) if ((r['mask']^m)>>j)&1)
        val=gap+r['best']
        if k<2048:
            assert val==costs[k][m]
            best=min(best,val)
            sw.update(dict(n=1,one_sided_optimal=int(gap==0),global_optimum=int(val==15),excess=gap))
        if k==0 or k>=2048:
            err=r['mask']^m
            focal=r['focal'][0]
            mtr=dict(n=1,global_optimum=int(val==15),excess=gap,trap_correct=int(not ((err>>focal)&1)),other_correct=int((err&~(1<<focal))==0))
            reprs.update(mtr);groups[r['rank'].bit_count()].update(mtr)
    assert sw['n']==reprs['n']==2048
    sw['minimum']=best
    return dict(sweep=dict(sw),presentation=dict(reprs),required_flips={str(i):dict(t) for i,t in sorted(groups.items())})
def main():
    index=json.loads((D/'index.json').read_text());totals={}
    models=['base','orient14']+[f'{c}-s{i}' for c in ['10','11'] for i in [42,73,109]]
    if (D/'supplement.json').is_file():
        saved=json.loads((D/'supplement.json').read_text())
        assert set(saved['files']).isdisjoint(index['files'])
        assert len(saved['sources'])==len(saved['files'])
        index['files'].update(saved['files'])
        for group in ['original','continuations']:
            assert set(saved[group]).isdisjoint(index['receipts'])
            index['receipts'].update(saved[group])
        assert set(saved['sources'].values())<={r['run'] for r in index['receipts'].values()}
    assert len(index['files'])==48 and len({x['call_sha256'] for x in index['receipts'].values()})==len(index['receipts'])>=16
    for side in ['lr','rl']:
        rows,ph,mat=panel(side)
        assert ph==index['prompt_sha256'][side]
        for arm in models:
            for seed in (42,43,44):
                key=f'{side}-{arm}-{seed}'
                pairs=unpack(D,index,key,rows)
                for m,masks in zip(('comparison','rank'),zip(*pairs,strict=True)):
                    totals[key+'-'+m]=score(rows,mat,masks)
    if sys.argv[1:]==['--json']:print(json.dumps(totals,sort_keys=True,indent=2));return
    assert totals==json.loads((D/'results.json').read_text())
    print('PASS. All 393,120 predictions and both directions of the twelve-leaf instance agree.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
