import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable);G=Path(sys.executable);deadline=time.time()+7200
subprocess.run([str(C),'strong_input_r9.py'],check=True)
subprocess.run([str(S),'score_round.py','r9strong_trainbank_input','--workers','1'],check=True)
before=json.loads((R/'runs/r9coverage_trainbank_input85/evaluation.json').read_text());after=json.loads((R/'runs/r9strong_trainbank_input/evaluation.json').read_text())
if after['mean_snr_db']<before['mean_snr_db']-.5:
 (R/'noisy_only_cache/train_noise_bank_r9/strong_pipeline_complete.json').write_text(json.dumps({'complete':True,'neural_stage_skipped':True,'reason':'Complete preconditioner mean SNR fell by more than .5dB'}));raise SystemExit(0)
while not (R/'runs/r9coverage_gap_trainbank_tf85/inference_complete.json').exists():
 assert time.time()<deadline
 time.sleep(1)
subprocess.run([str(G),'infer_bank_r9.py','--strong'],check=True)
tag='r9strong_gap_trainbank_tf85';subprocess.run([str(S),'score_round.py',tag,'--workers','1'],check=True)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base','r9_gap_trainbank_tf85_wave25','--expert',tag],check=True)
names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
(R/'noisy_only_cache/train_noise_bank_r9/strong_pipeline_complete.json').write_text(json.dumps({'complete':True,'neural_stage_skipped':False,'provided_clean_use':'Separate post-output numerical scoring only','routing':'Noisy-only correlation >= .9; fallback globally fixed 3.6509 candidate'}))
