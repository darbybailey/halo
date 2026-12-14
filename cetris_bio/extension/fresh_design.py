"""Draw new labelings on held-out shapes with at most one presentation per labeled tree."""
import ast,random,sys,json
from archive import HERE,encode,build,core,digest,line
sys.path.insert(0,str(HERE.parent/'experiments/verify15'))
import challenge,sweep,generate
def canon(t):
    return str(t) if type(t)==int else '('+','.join(sorted(map(canon,t)))+')'
def panel():
    seen=set()
    for q in build.prompts('test')+challenge.prompts()+sweep.prompts():
        tree=ast.literal_eval(q['messages'][0]['content'].splitlines()[1][5:])
        seen.add(canon(tree))
    keys=[];prompts=[]
    for n in range(6,10):
        rng=random.Random(f'cetris-fresh-dec14-0241/{n}')
        shapes=build.pools(n)['test']
        assert set(map(core.shape,shapes)).isdisjoint(map(core.shape,build.pools(n)['train']))
        for j in range(96):
            sk=shapes[j%len(shapes)]
            for trial in range(50000):
                seq=list(range(n));rng.shuffle(seq)
                t=generate.draw(sk,seq,rng)
                key=canon(t)
                if key not in seen:break
            else:raise RuntimeError('Exhausted shape')
            seen.add(key)
            row=dict(id=digest(('fresh384/1/'+core.expr(t)).encode())[:24],n=n,tree=t,shape=core.shape(t))
            keys.append(row)
            for mode in ('comparison','rank'):prompts.append(encode(row,t,mode))
    assert len(prompts)==len({q['id'] for q in prompts})==768
    assert len({q['shape'] for q in keys})==20
    return keys,prompts
if __name__=='__main__':
    k,q=panel();print(len(k),digest(b''.join(map(line,q))))
