import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
for script in ['multiframe_mvdr_r12.py','native_power_r12.py']:subprocess.run([str(C),script],check=True)
names=['r12_mvdr_L'+str(l)+'_a'+str(a) for l in [3,5] for a in [25,50,100]]+['r12_native_power_s50','r12_native_power_s100'];subprocess.run([str(S),'score_round.py',*names,'--workers','2'],check=True);(R/'research_r12/statistical_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate completed-output scoring only','github_modified':False}))
