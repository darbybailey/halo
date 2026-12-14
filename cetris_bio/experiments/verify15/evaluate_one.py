"""One-command evaluator for a local base or trained PEFT adapter with public data generation."""
import argparse, json, sys, os
from pathlib import Path
import audit, build, core, challenge, sweep
from decode_masks import decode, load_model, sha

def score(gen,seed,tree_seed,out,suite='test'):
    if suite in ('dev','test'):
        keys=list(build.cases(suite,tree_seed))
        inputs=build.prompts(suite,tree_seed)
        mode='mask'
    elif suite=='stress':
        keys=list(challenge.counterexamples())
        inputs=challenge.prompts()
        mode='mask'
    elif suite=='joint':
        inputs=sweep.prompts()
        mode='mask'
    elif suite=='control':
        inputs=build.controls()
        mode='control'
    else:raise ValueError(suite)
    values=decode(gen,inputs,seed,mode,batch=16)
    core.write(out,values)
    if suite=='control':return audit.control(values)
    if suite=='joint':return sweep.audit(iter(values))['counts']
    return audit.totals(audit.collect(keys,values))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--seed',required=True,type=int)
    cli.add_argument('--tree-seed',type=int,default=build.SEED)
    cli.add_argument('--adapter',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--suite',choices=['dev','test','control','stress','joint'],default='test')
    a=cli.parse_args()
    if a.out.exists():raise FileExistsError('Choose an unused output file')
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true')
    gen=load_model(a.adapter)
    results=score(gen,a.seed,a.tree_seed,a.out,a.suite)
    report=dict(base=core.MODEL,adapter_sha256=sha(a.adapter/'adapter_model.safetensors') if a.adapter else None,
                suite=a.suite,seed=a.seed,tree_seed=a.tree_seed,sha256=sha(a.out),scores=results)
    if a.suite=='test':report['primary']=results['comparison']['optimal_rate']
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':main()
