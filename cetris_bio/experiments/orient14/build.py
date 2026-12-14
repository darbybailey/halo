"""One-sided crossing minimization. No learned or external labels."""
import json, sys, random, hashlib, argparse
from pathlib import Path
from collections import Counter
from functools import lru_cache
if not (Path(__file__).parent/'core.py').exists():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import core, generate, replay

SEED=814733
NTRAIN=256
NDEV=32
NTEST=96
MODES=('comparison','rank')

@lru_cache(None)
def pools(n):
    shapes=sorted(generate.shapes(n),key=core.shape)
    random.Random(f'orient14/shapes/{n}').shuffle(shapes)
    a=max(1,len(shapes)//6)
    b=max(2,len(shapes)//4)
    return dict(dev=tuple(shapes[:a]),test=tuple(shapes[a:a+b]),train=tuple(shapes[a+b:]))

def rows(t):
    """Ranks of leaves in each input child block. Use input postorder throughout."""
    result=[]
    def walk(q):
        if isinstance(q,int):return [q]
        left=walk(q[0]); right=walk(q[1])
        result.append((left,right))
        return left+right
    labels=walk(t)
    if sorted(labels)!=list(range(len(labels))): raise ValueError('Not a permutation')
    return result

def encode(t,mode):
    header=('One tree is fixed in increasing rank order. Orient the other to minimize crossings. '
            'At each internal node keep its two child blocks (K) or flip them (F). '
            'In a tie keep. Output just one K or F per row, separated by spaces, in row order.\n'
            'Tree '+core.expr(t)+'\n')
    if mode=='comparison':
        text=('Rows in postorder. Each cross-child leaf pair contributes + when the first block leaf '
              'has lower rank and - otherwise. Keep if + occurs at least as often as -.\n')
        body=[' '.join('+' if x<y else '-' for x in a for y in b) for a,b in rows(t)]
    elif mode=='rank':
        text=('Postorder rows show ranks in the first and second child blocks separated by |. '
              'Flip exactly when more than half of cross-block pairs are inverted.\n')
        body=[core.vector(a)+' | '+core.vector(b) for a,b in rows(t)]
    else:raise ValueError(mode)
    return header+text+'\n'.join(str(j+1)+'. '+s for j,s in enumerate(body))

def optimal(t):
    """Independent objective via exhaustive legal right orders for fixed left ranks."""
    m=len(core.layout(t))-1
    x=''.join(map(str,range(m+1)))
    k,mask=min((core.count(x,core.layout(t,i)),i) for i in range(1<<m))
    return k,mask

def symbols(mask,m):
    return ' '.join('F' if (mask>>j)&1 else 'K' for j in range(m))

def parse(text,m):
    z=text.strip().split()
    if len(z)!=m or any(v not in ('K','F') for v in z):
        raise ValueError('Malformed mask')
    return sum((v=='F')<<j for j,v in enumerate(z))

def stats(t):
    return [sum(1 if x<y else -1 for x in a for y in b) for a,b in rows(t)]

def cases(split,seed=SEED):
    nitems={'train':NTRAIN,'dev':NDEV,'test':NTEST}[split]
    for n in (6,7,8,9):
        pool=pools(n)[split]
        rng=random.Random(f'orient14/{seed}/{split}/{n}')
        seen=set()
        for _ in range(nitems):
            while True:
                labels=list(range(n))
                rng.shuffle(labels)
                t=generate.draw(rng.choice(pool),labels,rng)
                if t not in seen:break
            seen.add(t)
            vector=stats(t)
            mask=sum(int(d<0)<<j for j,d in enumerate(vector))
            ident=core.digest(core.expr(t))[:24]
            yield dict(tree=t,id=ident,n=n,mask=mask,shape=core.shape(t),tie=vector.count(0))

def training():
    train=[]
    for k in cases('train'):
        for mode in MODES:
            m=[core.message('user',encode(k['tree'],mode)),core.message('assistant',symbols(k['mask'],k['n']-1))]
            train.append(dict(messages=m))
    r=random.Random(SEED)
    train.extend(dict(messages=q['messages']) for q in r.sample(replay.rehearsal(),256))
    r.shuffle(train)
    return train

def prompts(split,seed=SEED):
    return [dict(id=k['id']+'-'+mode,n=k['n'],mode=mode,messages=[core.message('user',encode(k['tree'],mode))])
            for k in cases(split,seed) for mode in MODES]

def controls():
    return [dict(id=k['id'],messages=k['messages']) for k in replay.controls()]

def validate():
    sets={}
    prompts_seen=set()
    for split in ('train','dev','test'):
        roots=set()
        for q in cases(split):
            t=q['tree']
            roots.add(q['shape'])
            assert optimal(t)[1]==q['mask']
            for mode in MODES:
                msg=encode(t,mode)
                assert msg not in prompts_seen
                prompts_seen.add(msg)
        for other in sets.values():assert roots.isdisjoint(other)
        sets[split]=roots
    train=training()
    actual={r['messages'][0]['content'] for r in train}
    assert len(actual)==len(train)==2304
    assert actual.isdisjoint({r['messages'][0]['content'] for r in controls()})
    return {k:len(v) for k,v in sets.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--split',choices=('train','dev','test','control','check'),required=True)
    p.add_argument('--seed',type=int,default=SEED)
    args=p.parse_args()
    if args.split=='check':
        print(validate())
    else:
        data=training() if args.split=='train' else controls() if args.split=='control' else prompts(args.split,args.seed)
        core.write(args.out,data)
        print(args.split,len(data),hashlib.sha256(args.out.read_bytes()).hexdigest())
