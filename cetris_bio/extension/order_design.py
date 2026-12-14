"""Change the presentation of a multiset, preserving every pair, every margin and every optimum."""
from archive import HERE,encode,build,core,digest,line
from collections import Counter
import random
VIEWS=('original','reverse','shuffle','ascending','descending','omit_tree')
def change(t,mode,view):
    rows=build.encode(t,mode).splitlines()
    assert rows[1]=='Tree '+core.expr(t)
    if view=='omit_tree':return '\n'.join(rows[:1]+rows[2:])
    rng=random.Random('cetris/row/v1/'+core.expr(t)+'/'+mode)
    def perm(s):
        z=s.split();original=z[:]
        if view=='reverse':z.reverse()
        elif view=='shuffle':rng.shuffle(z)
        elif view in ('ascending','descending'):z.sort(reverse=view=='descending')
        else:assert view=='original'
        assert Counter(z)==Counter(original)
        return ' '.join(z)
    for i,(a,b) in enumerate(build.rows(t),3):
        number,body=rows[i].split('. ',1)
        assert int(number)==i-2
        parts=[perm(f) for f in body.split(' | ')]
        if mode=='rank':
            x,y=[list(map(int,s.split())) for s in parts]
            assert sorted(x)==sorted(a) and sorted(y)==sorted(b)
            margin=sum(1 if p<q else -1 for p in x for q in y)
        else:
            assert len(parts)==1
            margin=parts[0].count('+')-parts[0].count('-')
        assert margin==sum(1 if p<q else -1 for p in a for q in b)
        rows[i]=number+'. '+' | '.join(parts)
    return '\n'.join(rows)

def panel():
    base=list(build.cases('test'));keys=[];prompts=[]
    assert len(base)==384
    for v,view in enumerate(VIEWS):
        for k in base:
            uid=k['id'] if v==0 else digest(('order/1/'+view+'/'+k['id']).encode())[:24]
            key=dict(id=uid,source=k['id'],n=k['n'],tree=k['tree'],shape=k['shape'],view=view)
            for mode in ('comparison','rank'):
                q=encode(key,k['tree'],mode)
                q['messages'][0]['content']=change(k['tree'],mode,view)
                prompts.append(q)
            keys.append(key)
    assert prompts[:768]==build.prompts('test')
    assert len(prompts)==len({q['id'] for q in prompts})==4608
    return keys,prompts
if __name__=='__main__':
    keys,rows=panel()
    print(len(rows),digest(b''.join(map(line,rows))))
