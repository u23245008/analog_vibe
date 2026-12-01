import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);deadline=time.time()+21600
while not ((R/'noisy_adaptation_r60/pipeline_complete.json').exists() and (R/'research_r61/pipeline_complete.json').exists()):
 assert time.time()<deadline;time.sleep(3)
m=json.loads((R/'noisy_adaptation_r60/training_manifest.json').read_text())
if m['selected_step']==0:raise SystemExit(0)
subprocess.run([str(G),'holdout_conditioned_r60.py'],check=True,cwd=R);subprocess.run([str(C),'score_holdout_r60.py'],check=True,cwd=R)
