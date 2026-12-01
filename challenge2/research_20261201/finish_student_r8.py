"""Wait for completed Noisy-only learning, infer all files, then score."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+7200
while True:
 p=R/'noisy_adaptation_r8/training_manifest.json'
 try:m=json.loads(p.read_text()) if p.exists() else {}
 except json.JSONDecodeError:m={}
 if m.get('complete'):break
 assert time.time()<deadline,'Adaptation did not finish';time.sleep(1)
assert m['provided_clean_used'] is False and m['validation_audio_used'] is False
data=json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'];base='r6_band_50_25_10';tag='r8_student_selected'
subprocess.run([str(G),'infer_student_r8.py','--noisy',str(Path(data)/'validation/noisy')],check=True)
subprocess.run([str(S),'score_round.py',tag,tag+'_legacy_tail','--workers','2'],check=True)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base',base,'--expert',tag],check=True)
names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
