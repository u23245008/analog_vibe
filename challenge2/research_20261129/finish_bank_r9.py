"""Run the expanded Noisy-only bank experiment, then separate complete-output scoring."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable);G=Path(sys.executable);deadline=time.time()+7200
required=[R/'noisy_only_cache/train_noise_bank_r9/complete.json',R/'runs/r9_gap_exact/inference_complete.json']
while not all(p.exists() for p in required):
 assert time.time()<deadline
 time.sleep(1)
for script in ['probe_bank_r9.py','cancel_bank_r9.py']:subprocess.run([str(C),script],check=True)
subprocess.run([str(S),'score_round.py','r9_trainbank_input85','r9_bank_direct25','r9_bank_direct50','--workers','2'],check=True)
subprocess.run([str(G),'infer_bank_r9.py'],check=True)
tag='r9_gap_trainbank_tf85';subprocess.run([str(S),'score_round.py',tag,'--workers','1'],check=True)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base','r8_gap_trainbank_wave25','--expert',tag],check=True)
names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
(R/'noisy_only_cache/train_noise_bank_r9/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Independent numerical scoring only, each complete candidate saved before scoring','final_expert':tag,'global_fusion_base':'r8_gap_trainbank_wave25','github_modified':False},indent=2))
