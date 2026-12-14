"""Brute-force ranks. Count both local orders for every split without the subset recurrence."""
import itertools, math, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'orient14'))
import build, core

def blocks(t):
    pairs=[]
    def reset(t,j):
        if isinstance(t,int):return j+1
        m=reset(t[0],j)
        k=reset(t[1],m)
        pairs.append((j,m,k))
        return k
    n=reset(t,0)
    return n,pairs

def twice_median(r):
    s=sorted(r)
    return s[len(s)//2]+s[(len(s)-1)//2]

def tally(t):
    n,slices=blocks(t)
    den=1<<(n-1)
    total=good=loss=always=0
    for ranks in itertools.permutations(range(n)):
        solutions=1
        choices=1
        penalty=0
        for i,j,k in slices:
            a=ranks[i:j]; b=ranks[j:k]
            inv=sum(x>y for x in a for y in b)
            diff=2*inv-len(a)*len(b)
            if diff==0:
                choices*=2
                solutions*=2
                continue
            delta=twice_median(a)-twice_median(b)
            if delta==0:
                penalty+=abs(diff)
            elif delta*diff>0:choices*=2
            else:
                choices=0
                penalty+=2*abs(diff)
        total+=den
        good+=choices
        always+=solutions
        loss+=penalty*(den//2)
    return dict(median_correct=good,total=total,excess=loss,unchanged_correct=always)

def main():
    doc=json.loads(Path(sys.argv[1]).read_text())
    matched=0
    events=0
    for n in (6,7,8,9):
        for t in build.pools(n)['test']:
            key=core.shape(t)
            observed=tally(t)
            if observed!=doc['per_shape'][key]:raise RuntimeError((key,observed,doc['per_shape'][key]))
            matched+=math.factorial(n)
            events+=observed['total']
            print('verified',key,matched,events,flush=True)
    print('All 20 shapes passed.',matched,'rank assignments and',events,'orientation draws.',flush=True)
if __name__=='__main__':main()
