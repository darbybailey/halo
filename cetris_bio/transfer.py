"""Two evaluation-only certificate families. Small exact subproblems from the research ledger."""
from collections import deque
from functools import lru_cache
from itertools import combinations
from random import Random
import re
from core import digest, message, vector

LCS = 'chvatal-sankoff-dna-alphabet'
BLOCK = 'transposition-diameter-s18'

def subseqs(s):
    return {''.join(s[i] for i in idx):''.join(map(str,idx))
            for length in range(1,len(s)+1) for idx in combinations(range(len(s)),length)}

def dp(x,y):
    row=[0]*(len(y)+1)
    for a in x:
        new=[0]
        for j,b in enumerate(y):
            new.append(row[j]+1 if a==b else max(new[-1],row[j+1]))
        row=new
    return row

def move(s,triple):
    i,j,k=map(int,triple)
    if not 0<=i<j<k<=len(s):
        raise ValueError('cuts')
    return s[:i]+s[j:k]+s[i:j]+s[k:]

@lru_cache(None)
def cuts(n):
    return [''.join(map(str,c)) for c in combinations(range(n+1),3)]

@lru_cache(None)
def paths(n):
    root=''.join(map(str,range(n)))
    result={root:[]}
    queue=deque([root])
    while queue:
        s=queue.popleft()
        for triple in cuts(n):
            t=move(s,triple)
            if t not in result:
                i,j,k=map(int,triple)
                result[t]=[f'{i}{i+k-j}{k}']+result[s]
                queue.append(t)
    return result

def replay_path(x,path):
    for triple in path:
        x=move(x,triple)
    return x

def pair_rows(family,source,group,k,choices):
    for a,(question,evidence,witness) in zip(('KEEP','FIX'),choices):
        answer=f'{evidence}\nVERDICT: {a} {k}'+(' '+witness if a=='FIX' else '')
        yield dict(id=digest(question)[:24],family=family,group=group,pair=digest(family+group)[:32],
                   action=a,k=k,source=source,reference=answer,messages=[message('user',question)])

def make():
    rng=Random(53047)
    rows=[]
    seen=set()
    for n in (6,7,8,9):
        for t in range(8):
            while True:
                x,y=(''.join(rng.choices('0123',k=n)) for _ in range(2))
                u,v=subseqs(x),subseqs(y)
                common=sorted(u.keys() & v.keys(),key=lambda s:(len(s),s))
                if common and len(common[-1])>=3 and x!=y and tuple(sorted([x,y])) not in seen:
                    break
            seen.add(tuple(sorted([x,y])))
            s=common[-1]
            k=len(s)
            bad=s[:k-1-t%2]
            choices=[]
            for word in [s,bad]:
                q=(f'Find a longest common subsequence of X={x} and Y={y}. The proposed zero-based '
                   f'index lists are {u[word]} and {v[word]}, one digit per index. The indices must '
                   'increase strictly and spell the same word. Output exactly two lines. First give '
                   'ROW: followed by the space-separated optimum lengths for all prefixes of Y in order, '
                   'including empty, versus the whole X. Then VERDICT: KEEP k if the proposal is longest, '
                   'otherwise VERDICT: FIX k L R with any two optimal digit index lists. k is the maximum length.')
                choices.append((q,'ROW: '+vector(dp(x,y)),u[s]+' '+v[s]))
            rows.extend(pair_rows(LCS,dict(x=x,y=y,good=[u[s],v[s]],bad=[u[bad],v[bad]]),
                                  '/'.join(sorted((x,y))),k,choices))
    for n in (5,6,7):
        table=paths(n)
        options=sorted(s for s in table if len(table[s])>=2)
        for x in rng.sample(options, 12 if n==7 else 10):
            best=table[x]
            k=len(best)
            # Length k+1 detour, with no repeated states, rather than an inverse pair.
            candidates=[]
            for triple in cuts(n):
                state=move(x,triple)
                if len(table[state])==k:
                    candidates.append([triple]+table[state])
            if not candidates:
                raise RuntimeError('No simple detour')
            bad=rng.choice(candidates)
            choices=[]
            for proposed in [best,bad]:
                q=(f'Sort {x} ascending using a minimum number of adjacent block swaps. A triple ijk '
                   f'means 0<=i<j<k<={n}. Swap slices [i,j) and [j,k) of the current string. Proposed '
                   f'triples: {" ".join(proposed)}. Output exactly two lines. First give STATES: followed by '
                   'the space-separated strings after each PROPOSED swap. Then VERDICT: KEEP k if shortest, '
                   'otherwise VERDICT: FIX k L R. k is minimum swaps. L is the first triple and R concatenates '
                   'all remaining triples of any shortest path. Each index is a digit. Here k>=2.')
                states=[replay_path(x,proposed[:j+1]) for j in range(len(proposed))]
                choices.append((q,'STATES: '+' '.join(states),best[0]+' '+''.join(best[1:])))
            rows.extend(pair_rows(BLOCK,dict(x=x,good=best,bad=bad),x,k,choices))
    rng.shuffle(rows)
    return rows

def check(row,text):
    if not isinstance(text,str) or len(text)>1024 or not text.isascii():
        return False
    lines=text.strip().splitlines()
    if len(lines)!=2:
        return False
    src,k=row['source'],row['k']
    x=src['x']
    prop=src['good' if row['action']=='KEEP' else 'bad']
    if row['family']==LCS:
        if lines[0]!='ROW: '+vector(dp(x,src['y'])):
            return False
    else:
        if lines[0]!='STATES: '+' '.join(replay_path(x,prop[:i+1]) for i in range(len(prop))):
            return False
    if row['action']=='KEEP':
        return lines[1]==f'VERDICT: KEEP {k}'
    match=re.fullmatch(r'VERDICT: FIX ([1-9]) ([0-9]+) ([0-9]+)',lines[1])
    if not match or int(match[1])!=k:
        return False
    l,r=match[2],match[3]
    if row['family']==LCS:
        y=src['y']
        if not all(len(t)==k and sorted(set(t))==list(t) and int(t[-1])<len(w)
                   for t,w in [(l,x),(r,y)]):
            return False
        return all(x[int(i)]==y[int(j)] for i,j in zip(l,r))
    if len(l)!=3 or len(r)!=3*(k-1):
        return False
    try:
        return replay_path(x,[l]+[r[i:i+3] for i in range(0,len(r),3)])==''.join(sorted(x))
    except ValueError:
        return False
