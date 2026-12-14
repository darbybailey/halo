"""CPU generator and offline scoring entry point. Paths are relative to the current directory."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import json
import random
from statistics import mean
from core import TASK, ROOT, components, read, write, message, digest, evaluate
from generate import build, SEED
import replay
import transfer

SPLITS=('train','dev','test','rollout','challenge','transfer','control')

def generate(folder, seed=None):
    folder=Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError('Use a new output directory')
    if seed is not None:
        if seed==SEED:
            raise ValueError('Choose a different seed')
        # Rebuild the frozen test pair set using its independent RNG.
        old=build(splits=('test','challenge'))
        old=old['test']+old['challenge']
        z=build(seed,('fresh',),{x['pair'] for x in old})
    else:
        z=build()
        z['transfer']=transfer.make()
        z['control']=replay.controls()
    for split,rows in z.items():
        write(folder/'keys'/f'{split}.jsonl',({k:v for k,v in q.items() if k!='messages'} for q in rows))
        if split=='train':
            mixed=[dict(messages=q['messages']+[message('assistant',q['reference'])]) for q in rows]
            replay_rows=replay.rehearsal()
            write(folder/'keys'/'replay.jsonl',replay_rows)
            mixed.extend(dict(messages=r['messages']) for r in replay_rows)
            random.Random(696).shuffle(mixed)
            write(folder/'train.jsonl',mixed)
        else:
            write(folder/f'{split}_prompts.jsonl',({'id':q['id'],'messages':q['messages']} for q in rows))
    return {s:len(v) for s,v in z.items()}

def fraction(vals):
    return round(mean(vals),6) if vals else None

def group_rate(vals):
    groups=defaultdict(list)
    for k,v in vals:
        groups[k].append(int(v))
    return {k:fraction(v) for k,v in sorted(groups.items())}

def score(keys,pred):
    index={p['id']:p['output'] for p in pred}
    if (not keys or len(index)!=len(pred) or len({x['id'] for x in keys})!=len(keys)
        or set(index)!={x['id'] for x in keys}):
        raise ValueError('Empty, duplicate, unknown or missing ID')
    rows=[]
    for q in keys:
        answer=index[q['id']]
        if q['family']=='control':
            ok=isinstance(answer,str) and answer.strip()==q['reference']
            info={'exact':ok}
        elif q['family']==TASK:
            info=components(q,answer)
        else:
            info={'exact':transfer.check(q,answer)}
        rows.append((q,info))
    summary={}
    for family in sorted({r[0]['family'] for r in rows}):
        w=[r for r in rows if r[0]['family']==family]
        stats={'n':len(w),'correct':sum(c['exact'] for _,c in w)}
        stats['exact']=stats['correct']/len(w)
        if family=='control':
            stats['by_category']=group_rate((q['category'],c['exact']) for q,c in w)
        else:
            pairs=defaultdict(list)
            for q,c in w:
                pairs[q['pair']].append(c['exact'])
            if not all(len(p)==2 for p in pairs.values()):
                raise ValueError('Score complete pairs only')
            stats['both']=fraction([int(all(v)) for v in pairs.values()])
            stats['by_action']=group_rate((q['action'],c['exact']) for q,c in w)
        if family==TASK:
            for label in ['verdict','c0','dl','dr','path','bound']:
                stats[label+'_accuracy']=fraction([int(c[label]) for _,c in w])
            stats['false_accept']=fraction([int(c['action']=='KEEP') for q,c in w if q['action']=='FIX'])
            stats['false_reject']=fraction([int(c['action']=='FIX') for q,c in w if q['action']=='KEEP'])
            stats['no_parseable_action']=sum(c['action']=='INVALID' for _,c in w)
            stats['outcomes']=dict(Counter(c['reason'] for _,c in w))
            stats['by_n']=group_rate((q['n'],c['exact']) for q,c in w)
            stats['by_defect']=group_rate((q['defect'],c['exact']) for q,c in w)
            stats['by_gap']=group_rate((q['c0']-q['k'],c['exact']) for q,c in w)
            stats['nonzero_candidate']=fraction([int(c['exact']) for q,c in w if q['c0']>0])
            stats['macro_topology']=fraction(list(group_rate((q['group'],c['exact']) for q,c in w).values()))
        summary[family]=stats
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    actions=parser.add_subparsers(dest='action',required=True)
    for name in ('build','fresh'):
        s=actions.add_parser(name)
        s.add_argument('folder')
        if name=='fresh':
            s.add_argument('seed',type=int)
    s=actions.add_parser('score')
    s.add_argument('key')
    s.add_argument('predictions')
    args=parser.parse_args()
    if args.action=='score':
        result=score(read(args.key),read(args.predictions))
    else:
        result=generate(args.folder,getattr(args,'seed',None))
    print(json.dumps(result,indent=2))
