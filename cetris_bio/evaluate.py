"""Generation with cached weights by default. No model libraries imported by the CPU tests."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from core import ROOT, MODEL, BUDGET, PROMPT_CAP, read, write, message, digest, public_text
from agent import public_instance, reviewed, clean
from tasks import score

CONFIG=json.loads((ROOT/'configs/generation.json').read_text())

def extract(raw,opened=False):
    # A template can supply the opening tag. Never log or grade an unfinished block.
    if opened and ('</think>' not in raw or '<think>' in raw):
        return ''
    return public_text(raw)

def render(tok,prompt,enable_thinking=CONFIG['enable_thinking']):
    return tok.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True,
                                   enable_thinking=enable_thinking)

def encode(tok,text):
    return tok(text,add_special_tokens=False).input_ids

def fits(tok,prompt,candidates):
    prefix=tok.apply_chat_template(prompt,tokenize=False,add_generation_prompt=False)
    if len(encode(tok,prefix))>PROMPT_CAP:
        return False
    for c in candidates:
        full=tok.apply_chat_template(prompt+c,tokenize=False,add_generation_prompt=False)
        if not full.startswith(prefix) or len(encode(tok,full[len(prefix):]))+2>BUDGET:
            return False
    return True

def inputs(tok,prompt,enable_thinking=CONFIG['enable_thinking']):
    text=render(tok,prompt,enable_thinking)
    ids=encode(tok,text)
    if len(ids)>PROMPT_CAP:
        raise ValueError('Prompt exceeds token cap')
    return ids,text.rfind('<think>')>text.rfind('</think>')

def visible(tok,ids,opened,truncated):
    if truncated:
        return ''
    tail=list(ids)
    while tail and tail[-1] in (tok.eos_token_id,tok.pad_token_id):
        tail.pop()
    s=tok.decode(tail,skip_special_tokens=False)
    for marker in [tok.eos_token,'<|im_end|>','<|endoftext|>']:
        if marker:
            s=s.split(marker,1)[0]
    return extract(s,opened)

def request_seed(seed,phase,identifier):
    return int(digest(f'{seed}/{phase}/{identifier}')[:8],16) % (2**31-1)

class Generator:
    def __init__(self,args):
        import torch
        from transformers import AutoTokenizer
        if torch.cuda.device_count()!=1:
            raise RuntimeError('Expose exactly one authorized CUDA device.')
        self.args=args
        self.backend=args.backend
        tokenizer=args.tokenizer or args.model
        self.tok=AutoTokenizer.from_pretrained(tokenizer,padding_side='left',local_files_only=True,
                                              trust_remote_code=False)
        self.tok.pad_token='<unk>'
        self.tokenizer_hash=digest(json.dumps([self.tok.get_vocab(),self.tok.chat_template,
            self.tok.eos_token_id,self.tok.pad_token_id],sort_keys=True))
        if self.backend=='vllm':
            from vllm import LLM, SamplingParams
            self.params=SamplingParams
            self.engine=LLM(model=args.model,tokenizer=tokenizer,trust_remote_code=False,
                            dtype='bfloat16',tensor_parallel_size=1,seed=42,
                            max_model_len=PROMPT_CAP+BUDGET,max_num_seqs=args.max_num_seqs,
                            generation_config='vllm',disable_log_stats=True)
        else:
            from transformers import AutoModelForCausalLM
            self.engine=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
                          dtype=torch.bfloat16,device_map={'':0},trust_remote_code=False)
            if args.adapter:
                from peft import PeftModel
                self.engine=PeftModel.from_pretrained(self.engine,str(args.adapter),local_files_only=True)
            self.engine.eval()

    def continuous(self,items,width,mode,seed,phase):
        # Give the scheduler the entire split. Seed each request by ID, independently of ordering.
        prompts=[{'prompt_token_ids':ids} for _,ids,_ in items]
        sampling=[self.params(n=width,seed=request_seed(seed,phase,i),max_tokens=BUDGET,
                  temperature=mode['temperature'],top_p=mode['top_p'],top_k=-1,
                  skip_special_tokens=False) for i,_,_ in items]
        results=self.engine.generate(prompts,sampling_params=sampling,use_tqdm=False)
        for (i,_,opened),out in zip(items,results,strict=True):
            choices=sorted(out.outputs,key=lambda c:c.index)
            if [o.index for o in choices]!=list(range(width)):
                raise RuntimeError('vLLM returned an incomplete group')
            yield i,[(o.token_ids,opened,o.finish_reason!='stop') for o in choices]

    def batched(self,items,width,mode,seed,phase):
        import torch
        from transformers import set_seed
        set_seed(request_seed(seed,phase,'batch'))
        size=max(1,self.args.batch//width)
        for j in range(0,len(items),size):
            batch=items[j:j+size]
            inp=self.tok.pad([{'input_ids':ids,'attention_mask':[1]*len(ids)}
                              for _,ids,_ in batch],padding=True,return_tensors='pt').to('cuda:0')
            start=inp['input_ids'].shape[1]
            with torch.inference_mode():
                out=self.engine.generate(**inp,max_new_tokens=BUDGET,do_sample=True,
                        temperature=mode['temperature'],top_p=mode['top_p'],top_k=0,
                        num_return_sequences=width,pad_token_id=self.tok.pad_token_id,
                        return_dict_in_generate=False)
            tails=out[:,start:].cpu().tolist()
            if len(tails)!=len(batch)*width:
                raise RuntimeError('Transformers returned an incomplete batch')
            for k,(i,_,opened) in enumerate(batch):
                group=[]
                for ids in tails[k*width:(k+1)*width]:
                    while ids and ids[-1]==self.tok.pad_token_id and self.tok.pad_token_id!=self.tok.eos_token_id:
                        ids.pop()
                    truncated=len(ids)>=BUDGET and self.tok.eos_token_id not in ids
                    group.append((ids,opened,truncated))
                yield i,group

    def sample(self,requests,width,mode,seed,phase):
        pending=[]
        for i,prompt in requests:
            try:
                ids,opened=inputs(self.tok,prompt,self.args.enable_thinking)
            except ValueError:
                if phase=='draft':
                    raise
                self.stats['review_prompt_errors']+=1
                continue
            pending.append((i,ids,opened))
        result={}
        if pending:
            generate=self.continuous if self.backend=='vllm' else self.batched
            for i,answers in generate(pending,width,mode,seed,phase):
                result[i]=[]
                for ids,opened,cut in answers:
                    self.stats['generated_tokens']+=len(ids)
                    self.stats['truncated_or_aborted']+=int(cut)
                    text=visible(self.tok,ids,opened,cut)
                    self.stats['empty_or_invalid']+=int(not text)
                    result[i].append(text)
        return result

def predict(engine,rows,mode,seed,collect,review):
    engine.stats=dict(generated_tokens=0,truncated_or_aborted=0,empty_or_invalid=0,review_prompt_errors=0)
    first=engine.sample([(r['id'],r['messages']) for r in rows],1,mode,seed,'draft')
    if not (collect or review):
        return [dict(id=r['id'],output=first[r['id']][0]) for r in rows],[]
    prompts={}
    for r in rows:
        i=r['id']
        try:
            prompts[i]=reviewed(r['messages'],public_instance(r['messages']),first[i][0])
        except ValueError:
            continue
    width=mode['group_size'] if collect else 1
    final=engine.sample(prompts.items(),width,mode,seed,'review')
    pred,dropped=[],[]
    for r in rows:
        i=r['id']
        try:
            if len(final.get(i,[]))!=width:
                raise ValueError('Missing group')
            cs=[[message('assistant',clean(t))] for t in final[i]]
            if collect:
                if not fits(engine.tok,prompts[i],cs):
                    raise ValueError('Template or length')
                pred.append(dict(id=i,draft=clean(first[i][0]),prompt=prompts[i],completions=cs))
            else:
                pred.append(dict(id=i,output=cs[0][0]['content']))
        except ValueError:
            dropped.append(i)
            if not collect:
                pred.append(dict(id=i,output=''))
    return pred,dropped

def arguments(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=MODEL)
    p.add_argument('--adapter',type=Path)
    p.add_argument('--tokenizer',help='Defaults to the model itself')
    p.add_argument('--backend',choices=['vllm','transformers'],help='Default vllm for full models, transformers for adapters')
    p.add_argument('--split',choices=['dev','test','challenge','control','transfer','fresh','rollout'],default='dev')
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--review',action='store_true')
    p.add_argument('--no-thinking',dest='enable_thinking',action='store_false',default=CONFIG['enable_thinking'],
                   help='Disable thinking in the generation template for both draft and review')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--seed',type=int,default=42)
    group.add_argument('--seeds',type=int,nargs='+',help='Reuse loaded model across seeds with {seed} in --out')
    p.add_argument('--batch',type=int,default=CONFIG['batch'],help='Transformers sequence budget')
    p.add_argument('--max-num-seqs',type=int,default=CONFIG['vllm_max_num_seqs'],help='vLLM scheduler capacity')
    p.add_argument('--out',required=True)
    p.add_argument('--public-download',action='store_true',help='Allow anonymous public model download for a clean judge host')
    p.add_argument('--gpu-approved',action='store_true')
    return p,p.parse_args(argv)

def main():
    start=perf_counter()
    p,a=arguments()
    if not a.gpu_approved:
        p.error('GPU execution is opt-in and requires prior approval.')
    a.backend=a.backend or ('transformers' if a.adapter else 'vllm')
    if a.adapter and a.backend!='transformers':
        p.error('Use Transformers for live adapters. vLLM expects a standalone merged model.')
    seeds=a.seeds or [a.seed]
    collect=a.split=='rollout'
    paths=[Path(a.out.replace('{seed}',str(seed))) for seed in seeds]
    targets=paths+[f.with_suffix('.meta.json') for f in paths]
    if len(set(targets))!=len(targets) or any(f.exists() for f in targets):
        p.error('Choose fresh output paths with {seed} for multiple seeds.')
    if min(a.batch,a.max_num_seqs)<1 or len(set(seeds))!=len(seeds):
        p.error('Choose positive batch sizes and unique seeds.')
    if a.review and a.split in ['control','transfer']:
        p.error('Local observation requires paired trees.')
    if collect and (a.data.resolve()!=(ROOT/'data').resolve() or len(seeds)!=1):
        p.error('Use one seed and the frozen rollout pool.')
    if a.split=='fresh' and a.data.resolve()==(ROOT/'data').resolve():
        p.error('Specify the minted fresh data with --data.')
    source=a.data/f'{a.split}_prompts.jsonl'
    rows=read(source)
    if not rows or len({r['id'] for r in rows})!=len(rows):
        p.error('Empty split or duplicate IDs')
    model_id=a.model
    os.environ.update(VLLM_NO_USAGE_STATS='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    if a.public_download:
        if a.adapter or a.tokenizer or Path(a.model).exists():
            p.error('Public download accepts one standalone repository ID only.')
        os.environ.pop('HF_HUB_OFFLINE',None)
        from huggingface_hub import snapshot_download
        a.model=snapshot_download(repo_id=model_id,token=False,
            allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','*.model','*.tiktoken'])
    os.environ['HF_HUB_OFFLINE']='1'
    engine=Generator(a)
    setup=perf_counter()-start
    mode=CONFIG['rollout' if collect else 'eval']
    for seed,path in zip(seeds,paths,strict=True):
        begin=perf_counter()
        pred,dropped=predict(engine,rows,mode,seed,collect,a.review)
        write(path,pred)
        meta=dict(model=model_id,model_resolved=a.model,adapter=str(a.adapter or ''),tokenizer=engine.tokenizer_hash,seed=seed,
                  split=a.split,n=len(rows),saved=len(pred),review=collect or a.review,dropped=dropped,
                  backend=a.backend,enable_thinking=a.enable_thinking,prompt_sha256=digest(source.read_text()),
                  sampling=mode,max_new_tokens=BUDGET,batch=a.batch,max_num_seqs=a.max_num_seqs,
                  output_sha256=digest(path.read_text()),setup_seconds=round(setup,4),**engine.stats)
        if not collect:
            meta['metrics']=score(read(a.data/'keys'/f'{a.split}.jsonl'),pred)
        meta['seed_seconds']=round(perf_counter()-begin,4)
        path.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(json.dumps(meta),flush=True)
        if not pred:
            raise SystemExit('No valid rollout groups.')

if __name__=='__main__':
    main()
