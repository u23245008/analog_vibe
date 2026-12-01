"""Score only completed full outputs; complete fixed Noisy-only fusion tests."""
import sys
from pathlib import Path
import sys,json,time,subprocess,argparse
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable)
p=argparse.ArgumentParser();p.add_argument('candidate');p.add_argument('--timeout',type=float,default=3600);a=p.parse_args();assert Path(a.candidate).name==a.candidate
deadline=time.time()+a.timeout
while not (R/'runs'/a.candidate/'inference_complete.json').exists():
 assert time.time()<deadline,'Inference did not complete';time.sleep(1)
m=json.loads((R/'runs'/a.candidate/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False and len(m['input_files'])==164
subprocess.run([str(S),'score_round.py',a.candidate,'--workers','1'],check=True)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--expert',a.candidate],check=True)
names=[a.candidate+'_calibrated100']+[a.candidate+'_'+mode+str(strength) for mode in ['wave','magnitude','envelope','suppress'] for strength in [10,25,50]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
