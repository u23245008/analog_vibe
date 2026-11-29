import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+3600
while not (R/'research_r15/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
subprocess.run([str(C),'consensus_cleanup_r15.py'],check=True)
names=[f'r15_sb_ode8_consensus_s{s}_p{p}' for s in [25,50,100] for p in [0,25]];subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
(R/'research_r15/consensus_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate completed-output numerical scores only','candidates':names}))
