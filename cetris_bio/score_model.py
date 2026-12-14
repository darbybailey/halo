"""One-model Halo evaluation. The empty checkpoint selects the base model."""
from pathlib import Path
import os,sys,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parent/'experiments/verify15'))
import evaluate_one
def main():
    ck=os.getenv('CHECKPOINT','')
    path=os.getenv('OUT','')
    if not path:path=str(Path(tempfile.mkdtemp())/'predictions.jsonl')
    sys.argv=[__file__,'--seed',os.environ.get('SEED','42'),'--out',path,'--tree-seed',os.environ.get('TREE_SEED','814733')]
    if ck:sys.argv+=['--adapter',ck]
    evaluate_one.main()
if __name__=='__main__':main()
