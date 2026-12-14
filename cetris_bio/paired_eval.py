"""Match the reporting convention of one result per seed and model, output outside the checkout."""
from pathlib import Path
import os, sys, argparse, statistics, json
sys.path.insert(0,str(Path(__file__).resolve().parent/'experiments/verify15'))
import evaluate_one as ev
import build
from decode_masks import attach,sha

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--adapter',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--tree-seed',type=int,default=build.SEED)
    q=a.parse_args()
    if q.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):raise ValueError('Use external output')
    q.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true')
    if not __debug__:raise RuntimeError('Assertions required')
    if sha(q.adapter/'adapter_model.safetensors')!=json.loads((Path(__file__).resolve().parent/'reports/adapter.json').read_text())['sha256']:raise ValueError('This reported result requires the original step 288 adapter')
    gen=ev.load_model()
    report=dict(tree_seed=q.tree_seed,adapter=sha(q.adapter/'adapter_model.safetensors'),runs={})
    for arm in ('base','tuned'):
        if arm=='tuned':attach(gen,q.adapter)
        nums=[]
        for seed in (42,43,44):
            name=f'{arm}-{seed}'
            p=q.out/(name+'.jsonl')
            row=ev.score(gen,seed,q.tree_seed,p)
            report['runs'][name]=dict(sha256=sha(p),scores=row)
            nums.append(row['comparison']['optimal_rate'])
        report[arm]=statistics.mean(nums)
    (q.out/'scores.json').write_text(json.dumps(report,indent=2,sort_keys=True))
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':main()
