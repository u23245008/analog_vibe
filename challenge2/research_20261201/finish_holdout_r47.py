import sys
from pathlib import Path
import time,json,subprocess
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);deadline=time.time()+7200
while not (R/'noisy_adaptation_r47/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
m=json.loads((R/'noisy_adaptation_r47/training_manifest.json').read_text())
if m['selected_step']==0:raise SystemExit(0)
subprocess.run([str(G),'holdout_physical_r47.py'],cwd=R,check=True);subprocess.run([str(C),'score_holdout_r47.py'],cwd=R,check=True)
