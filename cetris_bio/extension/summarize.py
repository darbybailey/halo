"""Rebuild all tables using exact integer counts, averaging only where indicated."""
from pathlib import Path
import json,sys,collections,statistics
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
names={'base':'Base','orient14':'Original adapter','00':'00 · control','01':'01 · paired','10':'10 · targeted','11':'11 · both'}
seeds=(42,73,109)
def hits(count,num='optimal',den='n'):
    assert 0<=count[num]<=count[den] and count[den]
    return count[num]/count[den]
def pct(r):return f'{100*r:.2f}'
def out(z):return f"{z['pp']:+.2f} [{z['interval95_pp'][0]:+.2f}, {z['interval95_pp'][1]:+.2f}]"
def table(header,rows):
    assert all(len(r)==len(header) for r in rows)
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [header,['---']+['---:']*(len(header)-1),*rows])
def pool(rows):
    ans=collections.Counter()
    for r in rows:ans.update(r)
    assert ans
    return ans
def group(data,arm,mode='rank'):
    return [v for k,v in data.items() if k.startswith(arm+'-') and k.endswith('/'+mode)]

def transfer():
    z=read(D/'transfer658/results.json');r=z['records'];sizes=(11,12)
    def count(k,n,mode='rank',part='ordinary'):
        return pool(v[f'{n}/{part}'] for v in group(r,k,mode))
    def balanced(k):
        return statistics.mean(hits(count(k,n)) for n in sizes)
    def score(k,kind='switch',mode='rank',metric='focal_all4'):
        return hits(pool(count(k,n,mode,kind) for n in sizes),metric,'quartets')
    t=[]; u=[]; w=[];c=z['contrasts']
    for k,name in names.items():
        t.append([name]+[pct(hits(count(k,n,m))) for n in sizes for m in ('comparison','rank')]+[pct(balanced(k))])
        for m in ('comparison','rank'):
            u.append([name+' · '+('signs' if m=='comparison' else 'ranks')]+[pct(score(k,kind,m,f)) for kind in ('switch','stable','tie') for f in ('focal_all4','optimal_all4')])
    for key,label in [('mean','Mean'),('median','Median'),('mixed','Agreement + fallback'),('exact','Exact')]:
        a,b=[hits(z['cpu'][f'{n}/{key}']) for n in sizes]
        t.append([label,pct(a),pct(a),pct(b),pct(b),pct((a+b)/2)])
    for k in ('01','11'):
        assert abs(100*(balanced(k)-balanced('00'))-c[k]['pp'])<1e-9
        for s in seeds:
            x,y=k+'-s'+str(s),'00-s'+str(s)
            effects=[100*(hits(count(x,n))-hits(count(y,n))) for n in sizes]
            w.append([k+' − 00',s,*[f'{p:+.2f}' for p in effects+[statistics.mean(effects),100*(score(x)-score(y))]]])
    md=f"""## Generalization across 658 larger shapes

The planned ordinary rank contrast was **{out(c['01'])} percentage points** for 01 minus 00. The separate replication of 11 minus 00 gave **{out(c['11'])}**. Each size receives half the weight. In brackets are paired 95% percentile intervals from 10,000 resamples of shapes within size. These describe reweighting the tested shapes with models fixed. They omit refitting uncertainty and have no multiple-comparison adjustment.

We used two labeled trees for each of 207 unordered shapes with 11 leaves and 451 with 12 leaves. We checked all legal orders for them and the separate interventions, {z['layouts']:,} layouts in total. Both training and the primary study used six to nine leaves. Signs give every pair comparison in a row. Ranks give the two blocks of numbers. Percentages measure any minimum-cost layout.

{table(['Model or rule','11 signs','11 ranks','12 signs','12 ranks','Balanced ranks'],t)}

### Rank differences by training seed

All differences are in percentage points. The last column uses only the adjacent-rank switches, with canonical correctness at the affected node on all four variants. The training runs in a contrast share a seed.

{table(['Training contrast','Seed','11 leaves','12 leaves','Balanced','Switch'],w)}

### Adjacent-rank interventions

We crossed a swap of two adjacent ranks with exchange of their two child blocks at their lowest common ancestor. The rank swap changes exactly one comparison. A switch reverses the required decision. A stable case keeps the same strict decision. A tie touches zero. There are 96 quartets of each kind. The first percentage for each kind requires the canonical decision at the affected node in all four versions. The second requires a globally optimal layout on all four versions and accepts ties either way. These criteria can diverge at ties.

{table(['Model and input','Switch node','Switch whole','Stable node','Stable whole','Tie node','Tie whole'],u)}

[Design](transfer658/design.md) · [All per-seed counts including excess crossings](transfer658/results.json)
"""
    return md,dict(ordinary=t,effects=w,perturbations=u,contrasts=c)

def witness():
    r=read(D/'witness/results.json');t=[];sides=[];bins=[]
    for a in ['base','orient14','10','11']:
        for m in ('comparison','rank'):
            v={side:[v for key,v in r.items() if key.startswith(side+'-'+a+'-') and key.endswith('-'+m)] for side in ('lr','rl')}
            assert len(v['lr'])==len(v['rl'])==(3 if a in ('base','orient14') else 9)
            choices=v['lr']+v['rl']
            rep=pool(x['presentation'] for x in choices)
            sweep=pool(x['sweep'] for x in choices)
            label=names[a]+' · '+('signs' if m=='comparison' else 'ranks')
            t.append([label,f"{rep['global_optimum']:,} / {rep['n']:,}",pct(hits(rep,'global_optimum')),pct(hits(rep,'trap_correct')),pct(hits(rep,'other_correct')),f"{rep['excess']/rep['n']:.3f}"])
            for side,vs in v.items():
                c=pool(x['sweep'] for x in vs)
                sides.append([label,side,pct(hits(c,'one_sided_optimal')),f"{c['global_optimum']} / {2*len(vs)}",', '.join(str(x['sweep']['minimum']) for x in vs)])
            vals=[pool(x['required_flips'][str(i)] for x in choices) for i in range(12)]
            assert sum(q['global_optimum'] for q in vals)==rep['global_optimum']
            bins.append([label]+[pct(hits(q,'global_optimum')) for q in vals])
    md=f"""## Every presentation of the twelve-leaf counterexample

The optimum is 15. The bidirectional mean-and-median rule returns 16. We used this single [counterexample](../boundary12/README.md) in both directions. Its printed orders already attain 15. Always keeping both children solves the printed example and just one of the 2,048 presentations of the tree to be oriented. Each test below holds the opposite tree at its displayed order. No decisions tie at the optimum.

The table averages both directions. The third column is the fraction reaching 15. The fourth covers just the misleading three-by-three decision. The fifth requires all ten other decisions to be correct. Excess is the mean number of extra crossings. Each observation is a transformation or repeated decoding of one matched pair.

{table(['Model and input','Optimal / trials','Optimal %','Focal %','Other ten %','Excess'],t)}

### Sweep over the opposite order

Here the input tree stays in its printed presentation and the opposite order varies. The first order is shared with the previous test. A best response minimizes cost for that fixed order. Only two opposite orders permit the global minimum. The last column gives the minimum over each full sweep, separately for every run. lr fixes the left tree, rl fixes the right.

{table(['Model and input','Fixed side code','Best response %','Reached 15 / possible','Sweep minima'],sides)}

### Optimal percentage by number of required flips

{table(['Model and input']+list(range(12)),bins)}

Four original calls timed out. Five complete decoding files were recovered from their volume snapshots and validated against the corresponding worker evidence. Seven single-seed continuation calls completed only the missing files. The [supplement](witness/supplement.json) identifies the source of each file. The four original calls are recorded as incomplete even when a partial output was usable.

[Design](witness/design.md) · [Per direction, seed and presentation group](witness/results.json)
"""
    return md,dict(presentation=t,sweep=sides,flips=bins)

def shift():
    z=read(D/'shift/results.json');r=z['records'];t=[];u=[];c=z['contrasts']
    for a,name in names.items():
        for m in ('comparison','rank'):
            rows=group(r,a,m)
            score=lambda view:pool(q[view] for q in rows)
            label=name+' · '+('signs' if m=='comparison' else 'ranks')
            t.append([label]+[pct(hits(score(v+'+'+str(j)))) for v in ('forward','reversed') for j in (0,10,100)])
            u.append([label]+[pct(hits(score('forward+'+str(j)),'same_nontied_as_unshifted')) for j in (10,100)]+[pct(hits(score('reversed+'+str(j)),'all_nonties_reversed')) for j in (0,10,100)])
    md=f"""## Renumbering the same leaves

Adding ten to the original labels changed the original adapter's optimum rate by **{out(c['comparison'])} percentage points** with signs and **{out(c['rank'])}** with ranks. Brackets show paired 95% shape-cluster percentile intervals with the fitted model fixed. The number of leaves, output length and correct decisions are unchanged. The shifted input lies outside the zero-based training convention. The unshifted control matched {sum(z['controls'].values())} of 6 original files.

### Optimal layouts, percent

The last three columns reverse relative rank before adding the offset.

{table(['Model and input','Original','+10','+100','Reverse','Rev +10','Rev +100'],t)}

### Consistency, percent

The first two columns require every non-tied decision to stay the same under translation. The last three require every non-tied decision to flip under rank reversal at the given offset. Consistency alone does not establish correctness.

{table(['Model and input','Same +10','Same +100','Flip all','Flip +10','Flip +100'],u)}

[Design](shift/design.md) · [All counts, controls and excess crossings](shift/results.json)
"""
    return md,dict(ordinary=t,consistent=u,contrasts=c,controls=z['controls'])

def roworder():
    z=read(D/'roworder/results.json');r=z['records'];t=[];u=[];c=z['contrasts']
    for a,name in names.items():
        for m in ('comparison','rank'):
            rows=group(r,a,m)
            label=name+' · '+('signs' if m=='comparison' else 'ranks')
            t.append([label]+[pct(hits(pool(q['views'][v] for q in rows))) for v in ('original','reverse','shuffle','ascending','descending','omit_tree')])
            j=pool(q['joint'] for q in rows)
            u.append([label,pct(hits(j,'optimal_all6')),pct(hits(j,'same_all6')),pct(hits(j,'changed_ties','ties')),pct(hits(j,'changed_nonties','nonties')),j['asc_only'],j['desc_only']])
    md=f"""## Changing the order of evidence

With exactly the same sign counts in each row, putting plus signs first versus minus signs first changed the original adapter's optimum rate by **{out(c['comparison'])} percentage points**. The rank comparison, sorting within each child separately, gave **{out(c['rank'])}**. Intervals use 10,000 paired bootstrap resamples of the 20 original shapes. The unaltered controls matched {sum(z['controls'].values())} of 6 original files. This experiment used decoding seed 42 for all models and also seeds 43 and 44 for the base and original adapter.

### Optimal layouts, percent

The rows retain their postorder positions. Reverse changes order inside lists, shuffle uses per-tree pseudorandom permutations, and the final column removes the redundant line displaying the tree. Ascending puts plus first for signs. Descending puts minus first.

{table(['Model and input','Original','Reverse','Shuffle','Ascending','Descending','No tree'],t)}

### Decisions across presentations

The first two columns require correctness on all views or identical non-tied decisions on all views. The next two give percentages of individual decisions changing between the two sorted versions. The last two give raw paired counts of trials where just one sorted version reached the optimum.

{table(['Model and input','All optimal %','All same %','Ties changed %','Non-ties changed %','Asc only','Desc only'],u)}

[Design](roworder/design.md) · [All counts and controls](roworder/results.json)
"""
    return md,dict(ordinary=t,changes=u,contrasts=c,controls=z['controls'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    blocks=[];data={}
    for name,func in [('transfer658',transfer),('witness',witness),('shift',shift),('roworder',roworder)]:
        if (D/name/'results.json').is_file():
            md,detail=func()
            blocks.append(md);data[name]=detail
    if '--json' in sys.argv:print(json.dumps(data,sort_keys=True,indent=2))
    else:print('\n'.join(blocks),end='')
