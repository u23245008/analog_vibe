"""Transfer only Noisy-only learning-induced changes to the preferred baseline."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+1200
while not (R/'runs/r7_student_selected/inference_complete.json').exists():
 assert time.time()<deadline;time.sleep(1)
m=json.loads((R/'runs/r7_student_selected/inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False and m['provided_clean_used_in_training'] is False
subprocess.run([str(C),'r3_context_delta.py','--base','r6_band_50_25_10','--original-expert','r6_gap_predictor','--context-parent','r7_student_selected','--tag','r7_learned_delta'],check=True)
names=[f'r7_learned_delta_{mode}{v}' for mode in ['wave','envelope'] for v in [25,50,100]]
subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
