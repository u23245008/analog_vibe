"""Separate coverage-diverse, wider noise-template experiment; no reference fitting."""
import sys
from pathlib import Path
import time,json,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable);G=Path(sys.executable);deadline=time.time()+7200
while not (R/'noisy_only_cache/train_noise_bank_r9/probe_coverage.json').exists():
 assert time.time()<deadline
 time.sleep(1)
subprocess.run([str(C),'cancel_bank_r9.py','--coverage'],check=True)
subprocess.run([str(S),'score_round.py','r9coverage_trainbank_input85','r9coverage_bank_direct25','r9coverage_bank_direct50','--workers','2'],check=True)
old=json.loads((R/'runs/r9_trainbank_input85/evaluation.json').read_text());new=json.loads((R/'runs/r9coverage_trainbank_input85/evaluation.json').read_text())
if new['mean_snr_db']<old['mean_snr_db']-.5:
 (R/'noisy_only_cache/train_noise_bank_r9/coverage_pipeline_complete.json').write_text(json.dumps({'complete':True,'neural_stage_skipped':True,'reason':'New complete preconditioner lost more than .5dB mean SNR versus earlier preconditioner; no filewise oracle selection'}));raise SystemExit(0)
while not (R/'runs/r9_gap_trainbank_tf85/inference_complete.json').exists():
 assert time.time()<deadline
 time.sleep(1)
subprocess.run([str(G),'infer_bank_r9.py','--coverage'],check=True)
tag='r9coverage_gap_trainbank_tf85';subprocess.run([str(S),'score_round.py',tag,'--workers','1'],check=True)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base','r8_gap_trainbank_wave25','--expert',tag],check=True)
names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
(R/'noisy_only_cache/train_noise_bank_r9/coverage_pipeline_complete.json').write_text(json.dumps({'complete':True,'neural_stage_skipped':False,'provided_clean_use':'Post-output numerical scoring only; global candidate comparison, never filewise oracle routing'}))
