"""Second implementation using clade flips on lists and a merge inversion count."""
from pathlib import Path
import hashlib,json,random
from itertools import combinations
from collections import Counter
from functools import lru_cache
import sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loads(p):return [json.loads(s) for s in p.read_text().splitlines()]

def parse(row):
    lines=row['messages'][0]['content'].splitlines()
    assert lines[1].startswith('Tree ')
    shape=json.loads(lines[1][5:].replace('(','[').replace(')',']'))
    def view(t):
        if type(t) is int:return (t,),'.'
        (xs,a),(ys,b)=map(view,t)
        seen.append((xs,ys))
        return xs+ys,'('+''.join(sorted([a,b]))+')'
    seen=[]
    leaves,family=view(shape)
    assert sorted(leaves)==list(range(len(leaves)))
    assert len(seen)==len(leaves)-1==len(lines)-3
    mode='comparison' if 'Each cross-child' in lines[2] else 'rank'
    for j,(l,r) in enumerate(seen,1):
        content=lines[j+2].split('. ',1)
        assert content[0]==str(j)
        if mode=='comparison':ref=['-' if y<x else '+' for x in l for y in r]
        else:ref=list(map(str,l))+['|']+list(map(str,r))
        assert ref==content[1].split()
    return shape,leaves,family,mode,tuple(lines[3:]),seen

def count(nums):
    def merge(xs):
        if len(xs)<=1:return list(xs),0
        m=len(xs)//2
        a,x=merge(xs[:m]);b,y=merge(xs[m:])
        c=[];s=x+y
        while a and b:
            if a[0]<b[0]:c.append(a.pop(0))
            else:
                c.append(b.pop(0));s+=len(a)
        return c+a+b,s
    return merge(nums)[1]

def apply(shape,bits):
    def emit(t):
        if isinstance(t,int):return [t]
        l=emit(t[0]);r=emit(t[1])
        return r+l if next(bits) else l+r
    return emit(shape)

def exact(shape,leaves,seen):
    def all_orders(t):
        if type(t) is int:return [[t]]
        left=all_orders(t[0]); right=all_orders(t[1])
        return [w for x in left for y in right for w in (x+y,y+x)]
    layouts=all_orders(shape)
    assert len(layouts)==1<<(len(leaves)-1)
    best=min(sum(v>u for v,u in combinations(z,2)) for z in layouts)
    target=[]
    for j,(l,r) in enumerate(seen):
        changes=sum(int(v>u)-int(v<u) for v in l for u in r)
        target.append(changes>0)
    assert count(apply(shape,iter(target)))==best
    return best,target

def test(root,results,split,seeds):
    prompt_sets={};shapes={};audit={}
    training=loads(root/'train.jsonl')
    for name in ('train','dev','test','stress'):
        data=training if name=='train' else loads(root/(name+'.jsonl'))
        checked=0; seen_content=set();fam=set()
        for row in data:
            if not row['messages'][0]['content'].startswith('One tree is fixed'):continue
            shape,leaves,family,mode,signature,seen=parse(row)
            seen_content.add((mode,signature));fam.add(family)
            if name=='train':
                best,target=exact(shape,leaves,seen)
                assert row['messages'][1]['content'].split()==['F' if b else 'K' for b in target]
            checked+=1
        assert checked==dict(train=2048,dev=256,test=768,stress=192)[name]
        prompt_sets[name]=seen_content;shapes[name]=fam
        audit[name]=dict(rows=checked,unique_payloads=len(seen_content),shapes=len(fam))
    for a,b in combinations(prompt_sets,2):
        assert prompt_sets[a].isdisjoint(prompt_sets[b]),(a,b)
        if {a,b}!={'test','stress'}:assert shapes[a].isdisjoint(shapes[b])
    meta=json.loads((results/'inference.json').read_text())
    assert meta['prompt_sha256']==sha(root/(split+'.jsonl'))
    totals={}
    prompts=loads(root/(split+'.jsonl'))
    targets=[parse(p) for p in prompts]
    minima=[exact(t,l,r)[0] for t,l,_,_,_,r in targets]
    for arm in ('base','orient14'):
        for seed in seeds:
            for style in ('mask','free'):
                fn=f'{arm}-{style}-{seed}.jsonl'
                if seed!=42 and style=='free':continue
                assert sha(results/fn)==meta['runs'][fn]['sha256']
                predictions=loads(results/fn)
                rec={mode:Counter(valid=0,optimal=0,items=0) for mode in ('comparison','rank')}
                for p,q,(t,l,f,mode,s,r),k in zip(prompts,predictions,targets,minima,strict=True):
                    assert p['id']==q['id'] and p['mode']==mode
                    answer=q['output'].split()
                    rec[mode]['items']+=1
                    if len(answer)!=len(l)-1 or not set(answer)<={'K','F'}:continue
                    rec[mode]['valid']+=1
                    val=count(apply(t,iter(z=='F' for z in answer)))
                    assert val>=k
                    rec[mode]['optimal']+=int(val==k)
                totals[fn]=rec
    return dict(data=audit,scores=totals)

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('results',type=Path)
    cli.add_argument('--split',choices=['test','dev'],default='dev')
    opts=cli.parse_args()
    print(json.dumps(test(opts.folder,opts.results,opts.split,[42] if opts.split=='dev' else [42,43,44]),indent=2,sort_keys=True))
