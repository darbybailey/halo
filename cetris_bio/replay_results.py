"""CPU-only replay of the published, saved one-sided comparisons."""
from pathlib import Path
import sys,json,tempfile,subprocess,statistics
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'experiments/verify15'))
import audit,independent,build,core,sweep,challenge
from decode_masks import sha
def checks():
    if not __debug__:raise RuntimeError('Run without -O')
    p=B/'reports';r=p/'heldout'
    j=lambda q:json.loads(q.read_text())
    meta=j(r/'inference.json')
    assert len(meta['runs'])==26
    assert all(sha(r/name)==v['sha256'] for name,v in meta['runs'].items())
    expected=j(p/'expected.json')
    assert expected==meta['input_digests']
    assert meta['adapter_sha256']==expected['adapter']==j(p/'adapter.json')['sha256']
    assert sha(B/'experiments/orient14/sft.yaml')==j(p/'adapter.json')['config_sha256']
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)
        digests=json.loads(subprocess.check_output([sys.executable,'-B',str(B/'prepare.py'),td],text=True))
        for key,h in expected['prompts'].items():assert digests[key+'.jsonl']==h
        assert digests['train.jsonl']==j(p/'adapter.json')['train_sha256']
        train={q['messages'][0]['content'] for q in core.read(folder/'train.jsonl')};assert len(train)==2304
        for key in ['dev','test','stress','joint','control']:
            assert not train.intersection(q['messages'][0]['content'] for q in core.read(folder/(key+'.jsonl'))),key
        x=independent.test(folder,r,'test',[42,43,44])
        assert x==j(p/'independent.json')
    report=audit.bundle(r,'test')
    hard=list(challenge.counterexamples())
    report['stress_references']=audit.baseline(hard)
    paired=[]
    for seed in [42,43,44]:
        pair=[]
        for name in ('base','orient14'):
            f=f'{name}-stress-{seed}.jsonl'
            report['arms'][f]=audit.totals(audit.collect(hard,core.read(r/f)))
            f=f'{name}-sweep-{seed}.jsonl'
            joint=sweep.audit(iter(core.read(r/f)))
            report['arms'][f]=joint['counts'];pair.append(joint['pairs'])
        for a,b in zip(*pair,strict=True):
            assert a[0]==b[0]
            paired.append((a[0],(b[1]+b[2]-a[1]-a[2])/2))
    report['paired']['joint']=audit.interval(paired)
    assert report==j(p/'recheck.json')
    for k,v in x['scores'].items():
        for mode,c in v.items():
            assert all(report['arms'][k][mode][m]==s for m,s in c.items())
    for name in ('base','orient14'):
        z=[report['arms'][f'{name}-mask-{seed}.jsonl']['comparison']['optimal'] for seed in (42,43,44)]
        print(name,z,'out of 384. Mean rate',statistics.mean(z)/384)
    print('PASS',report['paired']['mask-comparison'])
if __name__=='__main__':checks()
