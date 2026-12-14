"""Run the independent scorers, check the attendance of every worker and reconcile the public panels."""
from pathlib import Path
import hashlib,subprocess,sys,json,datetime
E=Path(__file__).resolve().parent
def read(f):
    return json.loads(f.read_text())
def main():
    ext={n:read(E/n/'index.json') for n in ('witness','shift','transfer658','roworder','fresh')}
    saved=read(E/'witness/supplement.json')
    main=read(E.parent/'atlas98/evidence.json')
    replay=read(E.parent/'reproduction/report.json')['receipt']
    full=[replay,*main['workers'].values(),*saved['continuations'].values()]
    for n,ix in ext.items():
        full.extend(ix['receipts'].values())
        expected={'witness':36,'shift':42,'transfer658':42,'roworder':18,'fresh':24}[n]
        assert len(ix['files'])==expected
        for h in ix['files'].values():
            assert len(bytes.fromhex(h['prediction_sha256']))==32
    assert len(saved['files'])==12 and len(saved['continuations'])==7
    assert sum(len(v['seeds']) for v in saved['original'].values())==5
    interrupted=list(saved['original'].values())
    assert len(full)==83 and len(interrupted)==4
    for field in ('app_sha256','call_sha256','run'):
        assert len({q[field] for q in full+interrupted})==87
    for v in full+interrupted:
        ts=datetime.datetime.fromisoformat
        assert ts(v['provider_created'])<=ts(v['submitted'])+datetime.timedelta(seconds=3)
        assert ts(v['submitted'])<=ts(v['start'])<=ts(v['provider_stopped'])+datetime.timedelta(seconds=3)
        for k in ('app_sha256','call_sha256'):assert len(bytes.fromhex(v[k]))==32
        if v in full:
            assert len(bytes.fromhex(v['receipt_sha256']))==32
            assert ts(v['start'])<=ts(v['finish'])<=ts(v['provider_stopped'])+datetime.timedelta(seconds=3)
            assert int((ts(v['finish'])-ts(v['start'])).total_seconds())==v['worker_seconds']
        else:assert v['local_status']=='TimeoutError'
    assert sum(v['worker_seconds'] for v in full)==33217
    if '--receipts-only' not in sys.argv:
        for script in ('transfer','shift','witness','roworder','votes','fresh'):
            subprocess.run([sys.executable,'-B',str(E/(script+'.py'))],check=True)
        import summarize
        text=(E/'README.md').read_text()
        for item in [summarize.transfer,summarize.witness,summarize.shift,summarize.roworder]:
            assert item()[0].strip() in text
    print('PASS. 87 distinct provider calls accounted for. 83 complete and four interrupted.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
