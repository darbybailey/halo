"""Exact finite tanglegram certificates. No dynamic code evaluation."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
MODEL = 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16'
BUDGET = 1024
PROMPT_CAP = 2048
TASK = 'tanglegram-maximum-crossing-number'

def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()

def dumps(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False)

def write(file, rows):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(''.join(dumps(x)+'\n' for x in rows), encoding='utf8')

def read(file):
    return [json.loads(s) for s in Path(file).read_text(encoding='utf8').splitlines() if s.strip()]

def message(role, text):
    return {'role': role, 'content': text}

def shape(t):
    if isinstance(t, int):
        return '.'
    return '(' + ''.join(sorted(map(shape, t))) + ')'

def expr(t):
    return str(t) if isinstance(t, int) else '('+','.join(map(expr, t))+')'

def topology(a, b):
    return '/'.join(sorted([shape(a), shape(b)]))

def partition(group):
    # Identical to the v1 hash partition, including under side exchange.
    if int(digest(group)[:8], 16) % 4 == 0:
        return 'test'
    return 'dev' if int(digest('dev.'+group)[:8], 16) % 8 == 0 else 'train'

def layout(t, flags=0, offset=0):
    if isinstance(t, int):
        return str(t)
    a = layout(t[0], flags, offset)
    b = layout(t[1], flags, offset+len(a)-1)
    return b+a if flags >> (offset+len(a)+len(b)-2) & 1 else a+b

def count(x, y):
    pos = {s:i for i,s in enumerate(y)}
    return sum(pos[i] > pos[j] for i,j in combinations(x,2))

def masks(t, pairs):
    """A subtree flip reverses exactly the pairs having this lowest common ancestor."""
    nodes = []
    def rec(node):
        if isinstance(node, int):
            return [node]
        a,b = map(rec, node)
        nodes.append(sum(1 << pairs[min(i,j),max(i,j)] for i in a for j in b))
        return a+b
    rec(t)
    return nodes

def all_masks(nodes):
    sums = [0]
    for m in nodes:
        sums += [x ^ m for x in sums]
    return sums

def instance(a,b):
    u,v = layout(a), layout(b)
    pairs = dict(zip(combinations(range(len(u)),2),range(100)))
    start = sum(1<<j for (x,y),j in pairs.items()
                if (u.index(str(x))<u.index(str(y))) != (v.index(str(x))<v.index(str(y))))
    return start, masks(a,pairs)+masks(b,pairs)

def solve(a,b):
    """Enumerate every orientation. Index bits are L1..Lm,R1..Rm, m=n-1."""
    start, ms = instance(a,b)
    m = len(ms)//2
    left,right = all_masks(ms[:m]), all_masks(ms[m:])
    # Variable i is the left orientation, low bits. Slice by the L1,L2 flags.
    counts = bytearray((x^y).bit_count() for u in right for y in [u^start] for x in left)
    bounds = [min(counts[j::4]) for j in range(4)]
    k = min(bounds)
    optima = [j for j,x in enumerate(counts) if x==k]
    return counts, bounds, optima

def spelling(j,m):
    return ('L' if j<m else 'R')+str(j%m+1)

def decode(a,b,index):
    m = len(layout(a))-1
    return layout(a,index), layout(b,index>>m)

def orientation(t,order):
    """Return postorder bits of a legal order, or raise on a split clade."""
    where = {v:j for j,v in enumerate(order)}
    if sorted(order)!=sorted(layout(t)):
        raise ValueError('labels')
    flips = []
    def rec(x):
        if isinstance(x,int):
            return [where[str(x)]]
        a,b = map(rec,x)
        w = a+b
        if max(w)-min(w)+1 != len(w):
            raise ValueError('noncontiguous clade')
        flips.append(int(min(b)<min(a)))
        return w
    rec(t)
    return sum(q<<j for j,q in enumerate(flips))

def vector(numbers):
    return ' '.join(map(str,numbers))

RULES = """Audit two rooted binary trees on matched digits. A legal order swaps the children of any internal nodes. Crossings count digit pairs in opposite order. Find the global minimum k. Number internal nodes 1..n-1 on each INPUT tree in left-right-root postorder, ignoring leaves. Optional working space may precede the answer. INV gives counts of later inverted digits at each position of the candidate left order. QUAD gives one optimal left/right witness per BOUND entry. End with CERTIFICATE: on its own line and exactly these six lines.
C0: candidate crossings
DL: space-separated count changes for each single left flip from the candidate
DR: same for right flips
BOUND: four minimum crossing counts over all drawings, fixing (L1,L2) to 00 10 01 11 respectively (0 as printed, 1 swapped)
PATH: - for KEEP, else flips with incremental changes like L2:-1 R1:0, no repeated node
VERDICT: KEEP k if optimal, else VERDICT: FIX k L R with legal optimal digit orders. Give exact integers throughout. No outside tools or claims of review."""

def prompt(a,b,x,y):
    return RULES+'\nLeft '+expr(a)+'\nRight '+expr(b)+'\nCandidate '+x+' '+y

def trace(a,b,counts,bounds,src,dst):
    m = len(layout(a))-1
    c0 = counts[src]
    delta = [counts[src^(1<<j)]-c0 for j in range(2*m)]
    flips = []
    state = src
    while state != dst:
        left = [j for j in range(2*m) if (state^dst)>>j&1]
        j = min(left, key=lambda j:(counts[state^(1<<j)],j))
        nxt = state ^ (1<<j)
        flips.append(spelling(j,m)+':'+str(counts[nxt]-counts[state]))
        state = nxt
    verdict = 'KEEP '+str(c0) if src==dst else 'FIX '+str(counts[dst])+' '+' '.join(decode(a,b,dst))
    x,y = decode(a,b,src)
    inv = [sum(y.index(t)<y.index(s) for t in x[i+1:]) for i,s in enumerate(x)]
    # The first attaining layout in each quadrant is canonical for this input.
    quad = ['/'.join(decode(a,b,4*counts[j::4].index(bounds[j])+j)) for j in range(4)]
    return '\n'.join(['INV: '+vector(inv),'QUAD: '+' '.join(quad),'CERTIFICATE:',
                       'C0: '+str(c0),'DL: '+vector(delta[:m]),'DR: '+vector(delta[m:]),
                       'BOUND: '+vector(bounds),'PATH: '+(' '.join(flips) or '-'),'VERDICT: '+verdict])

VERDICT = re.compile(r'VERDICT: (?:KEEP (0|[1-9][0-9]?)|FIX (0|[1-9][0-9]?) ([0-9]{6,9}) ([0-9]{6,9}))')
STEP = re.compile(r'([LR])([1-8]):([+-]?(?:0|[1-9][0-9]?))')
INT = re.compile(r'[+-]?(?:0|[1-9][0-9]?)')

def public_text(raw):
    """Remove one private thinking block. Some chat templates supply the opening tag."""
    if not isinstance(raw,str) or len(raw)>16384 or '\0' in raw:
        return ''
    raw=raw.strip()
    if raw.count('</think>')==1:
        prefix,raw=raw.split('</think>',1)
        if '<think>' in prefix and (not prefix.startswith('<think>') or prefix.count('<think>')!=1):
            return ''
    if '<think>' in raw or '</think>' in raw or '<|' in raw or '|>' in raw:
        return ''
    return raw.strip()

def certificate(answer):
    """Extract the unique answer block. No suffix fishing or competing public verdicts."""
    text=public_text(answer)
    if not text or text.count('VERDICT:')>1:
        return ''
    if 'CERTIFICATE:' in text:
        if text.count('CERTIFICATE:')!=1:
            return ''
        lines=text.splitlines()
        at=[j for j,line in enumerate(lines) if line.strip()=='CERTIFICATE:']
        if len(at)!=1 or any('VERDICT:' in line for line in lines[:at[0]]):
            return ''
        text='\n'.join(lines[at[0]+1:]).strip()
    # A bare six-line v2 answer or one directly following a closed thinking block is legal.
    return text if text.isascii() and len(text)<=2048 else ''

def components(row, answer):
    """Check independently verifiable fields. Never compare witness strings to the reference."""
    result = dict(c0=False, dl=False, dr=False, bound=False, path=False, verdict=False,
                  exact=False, action='INVALID', reason='format')
    lines = certificate(answer).splitlines()
    if not lines:
        return result
    a,b,u,v,k = (row[s] for s in ['a','b','x','y','k'])
    m = len(u)-1
    base = orientation(a,u) | (orientation(b,v)<<m)
    c0 = count(u,v)
    last = VERDICT.fullmatch(lines[-1])
    if last and sum('VERDICT:' in l for l in lines)==1:
        action = result['action'] = 'KEEP' if last[1] else 'FIX'
        if action != row['action']:
            result['reason'] = 'false_accept' if action=='KEEP' else 'false_reject'
        elif int(last[1] or last[2])!=k:
            result['reason'] = 'count'
        elif action=='FIX':
            try:
                orientation(a,last[3])
                orientation(b,last[4])
                result['verdict'] = count(last[3],last[4])==k
                result['reason'] = 'witness'
            except ValueError:
                result['reason'] = 'illegal'
        else:
            result['verdict'] = c0==k
    if result['verdict']:
        result['reason'] = 'trace'
    if len(lines)!=6:
        return result
    deltas = [count(*decode(a,b,base^(1<<j)))-c0 for j in range(2*m)]
    for field,line,expected in zip(['c0','dl','dr','bound'],lines,
                                   [[c0],deltas[:m],deltas[m:],row['bounds']]):
        prefix = field.upper()+': '
        nums = line[len(prefix):].split()
        result[field] = (line.startswith(prefix) and len(nums)==len(expected)
                         and all(INT.fullmatch(z) for z in nums) and list(map(int,nums))==expected)
    if last and lines[4].startswith('PATH: '):
        steps = lines[4][6:].split()
        if last[1]:
            result['path'] = steps==['-']
        elif 1<=len(steps)<=2*m:
            seen = set()
            state, val = base, c0
            for step in steps:
                match = STEP.fullmatch(step)
                if not match or int(match[2])>m or step[:2] in seen:
                    break
                seen.add(step[:2])
                j = int(match[2])-1+(m if match[1]=='R' else 0)
                state ^= 1<<j
                val += int(match[3])
                if val!=count(*decode(a,b,state)):
                    break
            else:
                result['path'] = decode(a,b,state)==(last[3],last[4]) and val==int(last[2])
    result['exact'] = all(result[z] for z in ('c0','dl','dr','bound','path','verdict'))
    if result['exact']:
        result['reason'] = 'correct'
    return result

def evaluate(row, answer):
    c = components(row,answer)
    return c['exact'],c['reason']
