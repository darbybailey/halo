"""Matched changes of label scale and direction for the original primary cases."""
import sys,hashlib,json,ast,re
from archive import HERE,encode,build,core,digest,line
def reflect(t,n):
    return n-1-t if isinstance(t,int) else tuple(reflect(k,n) for k in t)
def shift_prompt(text,mode,delta):
    # Only leaf labels and rank lists move. Row numbers, signed evidence and instructions are fixed.
    lines=text.splitlines()
    assert lines[1].startswith('Tree ') and lines[2].startswith(('Rows in postorder','Postorder rows'))
    def translate(s):return re.sub(r'[0-9]+',lambda m:str(int(m.group())+delta),s)
    lines[1]=translate(lines[1])
    if mode=='rank':
        for i in range(3,len(lines)):
            prefix,body=lines[i].split('. ',1)
            assert int(prefix)==i-2
            lines[i]=prefix+'. '+translate(body)
    return '\n'.join(lines)
def panel():
    base=list(build.cases('test'))
    assert len(base)==384
    keys=[];prompts=[]
    for rev in (False,True):
        for offset in (0,10,100):
            for k in base:
                t=reflect(k['tree'],k['n']) if rev else k['tree']
                uid=k['id'] if not rev and not offset else digest(f"shiftv1/{int(rev)}/{offset}/{k['id']}".encode())[:24]
                key=dict(id=uid,n=k['n'],shape=k['shape'],source=k['id'],offset=offset,reverse=rev,tree=t)
                for mode in ['comparison','rank']:
                    q=encode(key,t,mode)
                    s=q['messages'][0]['content']
                    changed=shift_prompt(s,mode,offset)
                    actual=ast.literal_eval(changed.splitlines()[1][5:])
                    def blocks(t):
                        if type(t)==int:return [t]
                        a,b=map(blocks,t)
                        rows.append((a,b))
                        return a+b
                    rows=[]
                    assert sorted(blocks(actual))==list(range(offset,offset+k['n']))
                    for row,(a,b) in zip(changed.splitlines()[3:],rows,strict=True):
                        body=row.split('. ',1)[1]
                        expected=(' '.join('+' if x<y else '-' for x in a for y in b) if mode=='comparison' else
                                  ' '.join(map(str,a))+' | '+' '.join(map(str,b)))
                        assert body==expected
                    q['messages'][0]['content']=changed
                    prompts.append(q)
                keys.append(key)
    assert prompts[:768]==build.prompts('test')
    assert len(prompts)==len({q['id'] for q in prompts})==4608
    assert len(keys)==2304
    return keys,prompts
if __name__=='__main__':
    a,b=panel()
    print('Cases',len(a),'prompts',len(b),'sha256',digest(b''.join(map(line,b))))
