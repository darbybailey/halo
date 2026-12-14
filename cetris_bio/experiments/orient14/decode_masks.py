"""Both arms get the same grammar, padding, sampling frequency and seed."""
from pathlib import Path
from types import SimpleNamespace
import sys, os, time, json, hashlib
if not (Path(__file__).parent/'core.py').exists():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from core import MODEL, read, write, digest
from evaluate import Generator, inputs, visible, request_seed

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def load_model(adapter=None):
    import torch
    assert torch.cuda.device_count()==1
    args=SimpleNamespace(model=MODEL,tokenizer=None,adapter=adapter,backend='transformers',
                         enable_thinking=False,batch=16,max_num_seqs=64)
    gen=Generator(args)
    assert gen.tokenizer_hash=='69dd0ee3deaa0ed714142b9c5420148c49dd24ea227b001aa5f7b796bba83265'
    return gen

def attach(gen,adapter):
    from peft import PeftModel
    gen.engine=PeftModel.from_pretrained(gen.engine,str(adapter),local_files_only=True)
    gen.engine.eval()

def token_pairs(tok):
    first,rest=[],[]
    for word in ('K','F'):
        for prefix,table in (('',first),(' ',rest)):
            ids=tok(prefix+word,add_special_tokens=False).input_ids
            if len(ids)!=1:raise RuntimeError('Unexpected tokenization')
            table.append(ids[0])
    for a,i in zip(('K','F'),first):
        for b,j in zip(('K','F'),rest):
            assert tok.decode([i,j],skip_special_tokens=False)==a+' '+b
    return first,rest

class MaskGrammar:
    def __init__(self,start,ids):
        self.start=start
        self.ids=ids
    def __call__(self,input_ids,scores):
        import torch
        allowed=self.ids[int(input_ids.shape[1]>self.start)]
        out=torch.full_like(scores,float('-inf'))
        out[:,allowed]=scores[:,allowed]
        return out

def decode(gen,prompts,seed,mode='mask',batch=16):
    import torch
    from transformers import set_seed,LogitsProcessorList
    tok=gen.tok
    token_ids=token_pairs(tok)
    answers={}
    for n in sorted({r.get('n',0) for r in prompts}):
        rows=[r for r in prompts if r.get('n',0)==n]
        set_seed(request_seed(seed,mode,str(n)))
        for j in range(0,len(rows),batch):
            group=rows[j:j+batch]
            ids=[inputs(tok,q['messages'],False) for q in group]
            if any(opened for _,opened in ids):raise RuntimeError('Thinking enabled')
            x=tok.pad([dict(input_ids=seq,attention_mask=[1]*len(seq)) for seq,_ in ids],
                      padding=True,return_tensors='pt').to('cuda:0')
            start=x['input_ids'].shape[1]
            limit=n-1 if mode=='mask' else 48 if mode=='control' else 24
            params=dict(max_new_tokens=limit,temperature=0.2,do_sample=True,top_k=0,top_p=1.0,
                        num_return_sequences=1,return_dict_in_generate=False,pad_token_id=tok.pad_token_id,
                        repetition_penalty=1.0)
            if mode=='mask':
                params['logits_processor']=LogitsProcessorList([MaskGrammar(start,token_ids)])
            with torch.inference_mode():
                out=gen.engine.generate(**x,**params)
            for q,tail in zip(group,out[:,start:].cpu().tolist(),strict=True):
                if mode=='mask':
                    assert len(tail)==limit
                    answer=tok.decode(tail,skip_special_tokens=False)
                    assert len(answer.split())==limit and set(answer.split())<={'K','F'}
                else:
                    while tail and tail[-1]==tok.pad_token_id and tok.pad_token_id!=tok.eos_token_id:tail.pop()
                    answer=visible(tok,tail,False,len(tail)>=limit and tok.eos_token_id not in tail)
                assert q['id'] not in answers
                answers[q['id']]=answer
    return [dict(id=p['id'],output=answers[p['id']]) for p in prompts]

def run(gen,arm,prompts,out,seed,mode,meta,batch=16):
    t=time.time()
    name=f'{arm}-{mode}-{seed}.jsonl'
    print('BEGIN',name,len(prompts),flush=True)
    results=decode(gen,prompts,seed,mode,batch)
    write(out/name,results)
    meta['runs'][name]=dict(sha256=sha(out/name),rows=len(results),seconds=round(time.time()-t,3),batch=batch)
    (out/'inference.json').write_text(json.dumps(meta,sort_keys=True,indent=2))
    print('END',name,meta['runs'][name],flush=True)

def metadata(gen,adapter,prompt):
    import torch,peft,transformers
    return dict(model=MODEL,revision=getattr(gen.engine.config,'_commit_hash',None),tokenizer=gen.tokenizer_hash,
                tokens=token_pairs(gen.tok),torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,
                adapter_sha256=sha(adapter/'adapter_model.safetensors'),prompt_sha256=sha(prompt),
                temperature=0.2,top_p=1.0,top_k=0,thinking=False,runs={})
