"""Review agent. This local observation deliberately does not read the optimum or keys."""
from core import count, orientation, decode, message, INT, certificate

def observation(x,draft):
    a,b,u,v=(x[t] for t in ('a','b','x','y'))
    m=len(u)-1
    start=orientation(a,u) | (orientation(b,v)<<m)
    c=count(u,v)
    changes=[count(*decode(a,b,start^(1<<i)))-c for i in range(2*m)]
    def verdict(label,expected):
        lines=[s[len(label):].split() for s in certificate(draft).splitlines() if s.startswith(label)]
        if len(lines)!=1 or len(lines[0])!=m or not all(INT.fullmatch(v) for v in lines[0]):
            return 'unreadable'
        return 'correct' if list(map(int,lines[0]))==expected else 'incorrect'
    return ('LOCAL_RECEIPT legal=yes C0='+str(c)+' DL='+verdict('DL: ',changes[:m])+
            ' DR='+verdict('DR: ',changes[m:])+' optimum=unchecked. Review your earlier draft. '
            'Use CERTIFICATE: on its own line followed by the six corrected lines. The receipt only audits the original candidate.')

def clean(s):
    if not isinstance(s,str) or len(s)>4096 or not s.strip() or any(z in s for z in ['<|','|>','<think>','</think>','\0']):
        raise ValueError('Invalid or reserved token in generated message')
    return s.strip()

def reviewed(messages,public,draft):
    text=clean(draft)
    return messages+[message('assistant',text),message('user',observation(public,text))]

def public_instance(messages):
    """Read only the literal tree and candidate lines of our trusted prompt."""
    import json
    lines=messages[0]['content'].splitlines()
    def tree(line,tag):
        if not line.startswith(tag):
            raise ValueError('Unexpected prompt')
        return json.loads(line[len(tag):].replace('(','[').replace(')',']'))
    _,u,v=lines[-1].split()
    return dict(a=tree(lines[-3],'Left '),b=tree(lines[-2],'Right '),x=u,y=v)
