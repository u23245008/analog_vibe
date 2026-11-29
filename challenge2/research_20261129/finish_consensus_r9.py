import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable);G=Path(sys.executable);deadline=time.time()+7200
before=json.loads((R/'runs/r9strong_trainbank_input/evaluation.json').read_text());after=json.loads((R/'runs/r9consensus_trainbank_input/evaluation.json').read_text());marker=R/'noisy_only_cache/train_noise_bank_r9/consensus_pipeline_complete.json'
if after['mean_snr_db']<before['mean_snr_db']-.1 or after['mean_pesq_wb']<before['mean_pesq_wb']-.02:
 marker.write_text(json.dumps({'complete':True,'neural_stage_skipped':True,'reason':'Completed multi-reference preconditioner failed the globally fixed fidelity gate'}));raise SystemExit(0)
while not (R/'runs/r9strong_gap_trainbank_tf85/inference_complete.json').exists():
 assert time.time()<deadline
 time.sleep(1)
subprocess.run([str(G),'infer_bank_r9.py','--consensus'],check=True)
tag='r9consensus_gap_trainbank_tf85';subprocess.run([str(S),'score_round.py',tag,'--workers','1'],check=True)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base','r9_gap_trainbank_tf85_wave25','--expert',tag],check=True)
names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
marker.write_text(json.dumps({'complete':True,'neural_stage_skipped':False,'provided_clean_use':'Post-output numerical scoring only','routing':'Noisy-derived multi-reference consensus confidence, not reference scores'}))
