"""Compare archived response files against the hashes returned by the timed worker."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Assertions required')
d=json.loads((root/'report.json').read_text())
assert d['timing']['base_cache_ref']==d['timing']['config_revision']
assert len(d['files'])==6
assert d['scores']['adapter']==json.loads((root.parent/'reports/adapter.json').read_text())['sha256']
for model,alias,correct in [('base','base',98),('tuned','orient14',1067)]:
    count=0
    for i in [42,43,44]:
        filename=f'{alias}-mask-{i}.jsonl'
        cur=root.parent/'reports/heldout'/filename
        scores=d['scores']['runs'][f'{model}-{i}']
        assert hashlib.sha256(cur.read_bytes()).hexdigest()==d['files'][filename]==scores['sha256']
        assert len(cur.read_text().splitlines())==768
        count+=scores['scores']['comparison']['optimal']
    assert count==correct and count/1152==d['scores'][model]
print('PASS. Six files and 4,608 generated responses match the timed reproduction.')
