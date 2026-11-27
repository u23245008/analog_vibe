import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Launch isolated evaluators only for completed, previously unscored runs."""
from pathlib import Path
import concurrent.futures,subprocess,json
R=Path(__file__).resolve().parents[1]
D='./dataset'
def score(folder):
 p=subprocess.run([sys.executable,str(R/'evaluate.py'),'--dataset',D,'--output',str(folder)],capture_output=True,text=True)
 if p.returncode:raise RuntimeError(folder.name+': '+p.stderr)
 j=json.loads((folder/'evaluation.json').read_text());return {'candidate':folder.name,'pesq':j['mean_pesq_wb'],'snr':j['mean_snr_db']}
if __name__=='__main__':
 pending=[p for p in sorted((R/'runs').iterdir()) if (p/'inference_complete.json').exists() and not (p/'evaluation.json').exists()]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(score,pending):print(json.dumps(result),flush=True)
