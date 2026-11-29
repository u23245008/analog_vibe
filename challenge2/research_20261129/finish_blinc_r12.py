import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
subprocess.run([str(C),'calibrate_blinc_r12.py'],check=True);names=['r12_blinc_'+m+'_'+c+'_s'+str(v) for m in ['ratio','wiener'] for c in ['am_pesq','cmgan_pesq'] for v in [25,50,100]];subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True);(R/'research_r12/blinc_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Post-output numerical scoring only','github_modified':False}))
