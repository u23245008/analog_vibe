"""Isolated post-output scoring of explicitly named completed experiments."""
import sys
from pathlib import Path
import argparse,concurrent.futures,json,subprocess
R=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('candidates',nargs='+');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 d=json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']
 def score(name):
  folder=R/'runs'/name;assert Path(name).name==name
  marker=json.loads((folder/'inference_complete.json').read_text());assert marker['complete'] and marker['provided_clean_used_in_inference'] is False
  if not (folder/'evaluation.json').exists():
   pr=subprocess.run([str(Path(sys.executable)),str(R/'evaluate.py'),'--dataset',d,'--output',str(folder)],capture_output=True,text=True)
   if pr.returncode:raise RuntimeError(name+pr.stderr)
  j=json.loads((folder/'evaluation.json').read_text());print(json.dumps({'candidate':name,**j}),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(score,a.candidates))
if __name__=='__main__':main()
