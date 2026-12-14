# SPDX-License-Identifier: 0BSD
"""Feed the published mathematical inputs to the independent C++17 enumeration."""
import concurrent.futures
import json
import pathlib
import subprocess

root=pathlib.Path(__file__).resolve().parent
def encode(t,n):
    a=[]
    def go(v):
        if type(v)==int:return v
        l,r=map(go,v)
        a.append(f'{l} {r}')
        return len(a)+n-1
    assert go(t)==2*n-2
    return '\n'.join(a)
def test(row):
    n,a,b=row
    data=f'{n}\n'+encode(a,n)+'\n'+encode(b,n)+'\n'
    proc=subprocess.run([str(root/'gray')],input=data,text=True,capture_output=True,check=True)
    n0,visits,best,mult=map(int,proc.stdout.split())
    assert n0==n and visits==2**(n-2)
    return dict(n=n,left_orders_mod_reversal=visits,minimum=best,minimizers=mult)
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Enable assertions")
    ref=json.loads((root/'evidence.json').read_text())
    jobs=[(t['leaves'],*t['trees'])for t in ref]
    assert [r[0]for r in jobs]==list(range(3,33))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(test,jobs[::-1]))[::-1]
    for row,t in zip(data,ref,strict=True):
        assert row['minimum']==t['lower'] and row['minimizers']==t['minimizers']
    assert sum(v['left_orders_mod_reversal']for v in data)==2**31-2
    print(json.dumps(data,indent=2))
