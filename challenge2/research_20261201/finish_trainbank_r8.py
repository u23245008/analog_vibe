"""Wait for all Noisy-only outputs before any independent scoring."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable)
tag='r8_gap_trainbank';deadline=time.time()+3600
while not (R/'runs'/tag/'inference_complete.json').exists():
 assert time.time()<deadline
 time.sleep(1)
subprocess.run([str(S),'score_round.py',tag,'--workers','1'],check=True)
subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base','r6_band_50_25_10','--expert',tag],check=True)
names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
