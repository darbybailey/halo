"""Run the full integer certificate, including the separate exhaustive pair-distance check."""
from pathlib import Path
from fractions import Fraction as Q
import json,hashlib,sys
from proof import verify
from expanded import check
here=Path(__file__).resolve().parent
def main():
    if not __debug__:raise RuntimeError('Use assertions')
    manifest=here/'SHA256SUMS'
    if manifest.is_file():
        for row in manifest.read_text().splitlines():
            h,n=row.split('  ',1)
            assert Path(n).name==n and hashlib.sha256((here/n).read_bytes()).hexdigest()==h
    cases=json.loads((here/'bounds.json').read_text())
    ratios=[];limits=[]
    for q in cases:
        r=verify(q,True)
        n=sum(q['weights']);ss=sum(k*k for k in q['weights'])
        gap=min(q['lr'],q['rl'])-q['opt']
        assert gap>0 and gap==r['gap'] and n==r['n']
        ratio=Q(min(q['lr'],q['rl']),q['opt'])
        bound=Q(gap,n*n-ss)
        assert ratio<=3 and bound<=Q(1,4)
        ratios.append(ratio);limits.append(bound)
        # Recheck the closed form for eight depths, with only exact integers and fractions.
        previous=[0,0,0];base=[q['opt'],q['lr'],q['rl']]
        for depth in range(1,9):
            costs=[n**(2*depth-2)*a+ss*b for a,b in zip(base,previous)]
            gapd=min(costs[1:])-costs[0]
            assert Q(gapd,n**(2*depth))==bound*(1-Q(ss,n*n)**depth)
            assert Q(min(costs[1:]),costs[0])==ratio
            previous=costs
        print(q['name'],n,'leaves, optimum',q['opt'],'rule',q['lr'],q['rl'],'ratio',ratio,'limit coefficient',bound,flush=True)
        if n<=110 and '--skip-expanded' not in sys.argv:check(q)
    assert max(ratios)>Q(115,100) and max(limits)>Q(1,70)
    assert max(ratios)==Q(21979,19069) and max(limits)==Q(1912568,132363339)
    directed=json.loads((here/'directional.json').read_text())
    assert len(directed)==2
    for q in directed:
        r=verify(q,True)
        assert r['gap']==0 and q['lr']>q['opt']==q['rl']
        n=r['n'];s=sum(x*x for x in q['weights'])
        gain=q['lr']-q['opt']
        f=Q(gain,n*n-s)
        ratio=Q(q['lr'],q['opt'])
        if q['name']=='directed ratio':assert ratio==Q(41561,33606)>Q(12367,10000)
        else:assert q['name']=='directed additive' and f==Q(375858,18496175)>Q(1,50)
        print(q['name'],n,'leaves, ratio',ratio,'coefficient',f,'both directions together recover optimum',flush=True)
    from upper import local,global_check,limits
    local(12)
    global_check()
    limits()
    print('PASS. The finite certificates and all checked recurrence identities agree.')
if __name__=='__main__':main()
