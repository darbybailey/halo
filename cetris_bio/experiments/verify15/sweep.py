"""Fixed independent pipeline evaluation on new test-partition pairs."""
from pathlib import Path
import random, json, argparse, sys
from collections import Counter
import compose, build, core, generate

def problem_set(seed=14971):
    seen=set()
    for n in (6,7,8,9):
        opts=[(a,b) for a in generate.shapes(n) for b in build.pools(n)['test']
              if core.partition(core.topology(a,b))=='test']
        assert opts
        r=random.Random(f'joint/{seed}/{n}')
        each=0
        while each<8:
            u,v=r.choice(opts)
            labels=list(range(n));r.shuffle(labels);a=generate.draw(u,labels,r)
            labels=list(range(n));r.shuffle(labels);b=generate.draw(v,labels,r)
            pair=generate.isotype(a,b)
            if pair in seen:continue
            costs,bounds,opt=core.solve(a,b)
            if min(bounds)==0:continue
            kind='near' if each<4 else 'multi' if each<7 else 'trap'
            defect=generate.choose_bad(n,costs,opt,kind,r)
            if not defect:continue
            seen.add(pair);each+=1
            candidates=[]
            for index,action in ((r.choice(opt),'KEEP'),(defect[0],'FIX')):
                x,y=core.decode(a,b,index)
                candidates.append(dict(a=a,b=b,x=x,y=y,k=min(bounds),c0=costs[index],
                                       bounds=bounds,action=action,defect=kind if action=='FIX' else 'good'))
            yield a,b,candidates

def prompts():
    return [p for a,b,_ in problem_set() for p in compose.tasks(a,b)]

def audit(predictions):
    counts=Counter()
    pairs=[]
    for a,b,candidates in problem_set():
        tasks=list(compose.tasks(a,b))
        masks=[]
        for task in tasks:
            r=next(predictions)
            if r['id']!=task['id']:raise ValueError('Out of order')
            masks.append(r['output'])
        result=compose.shortlist(a,b,masks)
        counts['model_masks']+=len(tasks)
        counts['pairs']+=1
        counts['quad_exact']+=int([v[0] for v in result]==candidates[0]['bounds'])
        counts['optimum_hit']+=int(min(result)[0]==candidates[0]['k'])
        passes=[]
        for k in candidates:
            answer=compose.compile_answer(a,b,k['x'],k['y'],result)
            flags=core.components(k,answer)
            counts['items']+=1
            for field in ('c0','dl','dr','bound','path','verdict','exact'):counts[field]+=int(flags[field])
            counts[k['action']+'_exact']+=int(flags['exact'])
            if k['action']=='FIX':counts['false_approval']+=int(flags['action']=='KEEP')
            passes.append(int(flags['exact']))
        counts['both']+=int(all(passes))
        pairs.append([core.topology(a,b),*passes])
    if next(predictions,None) is not None:raise ValueError('Extra masks')
    return dict(counts=dict(counts),pairs=pairs)

def fixtures(policy):
    from statistics import median
    for a,b,_ in problem_set():
        for j,p in enumerate(compose.tasks(a,b)):
            t=compose.reduce_right(b,core.layout(a,j))
            if policy=='exact':
                mask=sum((d<0)<<i for i,d in enumerate(build.stats(t)))
            elif policy=='median':
                mask=sum((median(l)>median(r))<<i for i,(l,r) in enumerate(build.rows(t)))
            elif policy=='random':mask=random.Random('fix/'+p['id']).randrange(1<<(p['n']-1))
            elif policy=='constant':mask=0
            else:raise ValueError(policy)
            yield dict(id=p['id'],output=build.symbols(mask,p['n']-1))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save-prompts',type=Path)
    p.add_argument('--predictions',type=Path)
    a=p.parse_args()
    if a.save_prompts:core.write(a.save_prompts,prompts())
    elif a.predictions:print(json.dumps(audit(iter(core.read(a.predictions))),sort_keys=True))
    else:
        for name in ('exact','constant','random','median'):
            counts=audit(fixtures(name))['counts']
            if name=='exact':assert counts['exact']==64 and counts['both']==32
            print(name,counts)
