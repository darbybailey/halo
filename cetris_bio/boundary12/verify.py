"""Replay both exhaustive checks and the explicit counterexample without network access."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,os,math,subprocess,tempfile,sys
from verify12 import run
ROOT=Path(__file__).resolve().parent
def verify():
    if not __debug__:raise RuntimeError('Assertions required')
    if (ROOT/'SHA256SUMS').is_file():
        for line in (ROOT/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            assert Path(f).name==f and hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
    result=run()
    assert json.loads(json.dumps(result))==json.loads((ROOT/'witness.json').read_text())
    print('Witness passed. 4,194,304 pairs, exact 15, both heuristic minima 16.',flush=True)
    workers=max(1,min(6,os.cpu_count() or 1))
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td)
        for name in ['bidirectional','crosscheck']:
            subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O3',str(ROOT/(name+'.cpp')),'-o',str(temp/name)],check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n in range(2,12):
                parts=min(n,workers)
                def one(i):
                    line=subprocess.check_output([str(temp/'bidirectional'),str(n),str(i),str(parts)],text=True).split()
                    assert line[:4]==['PASS',str(n),str(i),str(parts)] and len(line)==9,line
                    return list(map(int,line[4:]))
                totals=list(map(sum,zip(*pool.map(one,range(parts)))))
                assert totals==json.loads((ROOT/'counts.json').read_text())[str(n)]
                assert totals[0]==math.factorial(n) and totals[4]==0
                print(n,*totals,flush=True)
        r=subprocess.check_output([str(temp/'crosscheck')],text=True)
        print(r,end='')
        assert r.split()==('obstructions 185 placements 4296384 unique 3126372 both 402496 possible 4310 candidates 6250802 no_strict_improvement 460 all_rescued_by_tie').split()
    print('PASS. The first failure of the specified bidirectional rule occurs at 12 leaves.')
if __name__=='__main__':verify()
