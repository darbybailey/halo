"""Lossless conversion between synthetic response files and postorder bit vectors."""
from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments/orient14'))
import build,core
def digest(x):return hashlib.sha256(x).hexdigest()
def line(q):return (json.dumps(q,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def encode(key,t,mode):
    return dict(id=key['id']+'-'+mode,n=key['n'],mode=mode,messages=[core.message('user',build.encode(t,mode))])
def unpack(folder,index,k,keys):
    path=folder/(k+'.txt')
    spec=index['files'][k]
    raw=path.read_bytes()
    if digest(raw)!=spec['mask_sha256']:raise ValueError('Damaged masks')
    seq=raw.decode('ascii').splitlines()
    assert len(seq)==len(keys)
    h=hashlib.sha256()
    masks=[]
    for s,row in zip(seq,keys,strict=True):
        assert len(s)==6
        a,b=int(s[:3],16),int(s[3:],16)
        for mode,m in zip(('comparison','rank'),(a,b)):
            assert m<1<<(row['n']-1)
            value=' '.join('F' if m>>j&1 else 'K' for j in range(row['n']-1))
            h.update(line(dict(id=row['id']+'-'+mode,output=value)))
        masks.append((a,b))
    assert h.hexdigest()==spec['prediction_sha256']
    return masks
def pack(path,keys,folder,name):
    predictions=[json.loads(r) for r in path.read_text().splitlines()]
    assert len(predictions)==2*len(keys)
    out=[]
    for i,row in enumerate(keys):
        codes=[]
        for j,mode in enumerate(['comparison','rank']):
            p=predictions[2*i+j]
            assert p['id']==row['id']+'-'+mode and set(p)=={'id','output'}
            wins=p['output'].split()
            assert len(wins)==row['n']-1 and set(wins)<={'K','F'}
            mask=int(''.join('1' if x=='F' else '0' for x in reversed(wins)),2)
            codes.append(f'{mask:03x}')
        out.append(''.join(codes))
    target=folder/(name+'.txt')
    target.write_text('\n'.join(out)+'\n')
    meta=dict(mask_sha256=digest(target.read_bytes()),prediction_sha256=digest(path.read_bytes()))
    unpack(folder,{'files':{name:meta}},name,keys)
    return meta
