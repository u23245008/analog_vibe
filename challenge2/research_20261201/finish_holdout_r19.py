import sys
from pathlib import Path
import subprocess,json,time
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);deadline=time.time()+10800
while not all((R/p).exists() for p in ['noisy_adaptation_r19/pipeline_complete.json','research_r22/pipeline_complete.json']):
 assert time.time()<deadline;time.sleep(3)
subprocess.run([str(G),'holdout_reference_r19.py'],check=True);subprocess.run([str(C),'score_holdout_r19.py'],check=True)
