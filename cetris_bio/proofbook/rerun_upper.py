# SPDX-License-Identifier: 0BSD
"""Run locally built copies of the public upper-bound checker from #545."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Enable assertions.')
assert hashlib.sha256((root/'front.cpp').read_bytes()).hexdigest()=='37cb3357b0225bfa6d75a4000cc2877315c331aa8b021186cf463fe3d3b5aac3'
cases=json.loads((root/'evidence.json').read_text())
subset=list(map(int,sys.argv[1:])) or list(range(3,33))
assert subset and all(3<=k<=32 for k in subset)
for row in cases:
    n=row['leaves']
    if n not in subset:continue
    for prog,field in [('front','visits'),('plain','plain_visits')]:
        c=row['cutoff'];b=row['upper']
        assert n*(n-1)//2-2*b-2==c
        run=subprocess.run([str(root/prog),str(n),str(c)],text=True,capture_output=True,check=True)
        assert run.stdout.splitlines()[-1]==f'n={n} cutoff={c} exceptions=0 upper={b}'
        assert re.search(r'^states (\d+) memo \d+ splits \d+ hits 0 CPU',run.stdout,re.M)[1]==str(row[field])
        assert 'skips 0 ' in run.stdout
        print(f'{prog}: n={n}, cutoff={c}, no exceptions, upper={b}',flush=True)
