"""Launch isolated evaluators only for completed, previously unscored runs."""
import sys
from pathlib import Path
import concurrent.futures,subprocess,json
R=Path(__file__).resolve().parent
D='C:/Users/solar/학교/2026-2 수업자료/신호및시스템/실습/상하이조 프로젝트/2차/deep_learning_noise_reduction_challenge'
def score(folder):
 p=subprocess.run([str(Path(sys.executable)),str(R/'evaluate.py'),'--dataset',D,'--output',str(folder)],capture_output=True,text=True)
 if p.returncode:raise RuntimeError(folder.name+': '+p.stderr)
 j=json.loads((folder/'evaluation.json').read_text());return {'candidate':folder.name,'pesq':j['mean_pesq_wb'],'snr':j['mean_snr_db']}
if __name__=='__main__':
 pending=[p for p in sorted((R/'runs').iterdir()) if (p/'inference_complete.json').exists() and not (p/'evaluation.json').exists()]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(score,pending):print(json.dumps(result),flush=True)
