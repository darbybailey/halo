"""Generate original synthetic datasets and a path-resolved training recipe outside the checkout."""
from pathlib import Path
import argparse, json, hashlib, sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/orient14'))
sys.path.insert(0,str(ROOT/'experiments/verify15'))
import build,core,replay,generate,challenge,sweep

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    a=cli.parse_args()
    target=a.out.expanduser().resolve()
    if target.is_relative_to(ROOT.parent):raise ValueError('Use an output directory outside the repository')
    if target.exists() and any(target.iterdir()):raise FileExistsError('Choose a new directory')
    target.mkdir(parents=True,exist_ok=True)
    config=ROOT/'experiments/orient14/sft.yaml'
    rows=build.training()
    expected='8cf6b771aac27cac8f55f5785560a34f3f677b6496dcdfdf605379fee18d5ec2'
    for name in ('dev','test'):core.write(target/(name+'.jsonl'),build.prompts(name))
    core.write(target/'control.jsonl',build.controls())
    core.write(target/'stress.jsonl',challenge.prompts())
    core.write(target/'joint.jsonl',sweep.prompts())
    path=target/'train.jsonl'
    core.write(path,rows)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    text=config.read_text()
    assert text.count('cetris_bio/data/train.jsonl')==1
    (target/'sft.yaml').write_text(text.replace('cetris_bio/data/train.jsonl',json.dumps(str(path))))
    print(json.dumps({q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(target.glob('*.jsonl'))},sort_keys=True))
if __name__=='__main__':main()
