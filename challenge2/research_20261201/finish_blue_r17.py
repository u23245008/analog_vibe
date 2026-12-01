import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
call(G,'infer_blue_r17.py');call(S,'score_round.py','r17_blue_public100','--workers','1');call(C,'fusion_r17.py','--expert','r17_blue_public100','--tag','r17_blue_fusion');call(S,'score_round.py',*[f'r17_blue_fusion_a{a}_p{b}' for a in [10,25,50] for b in [50,100]],'--workers','3');(R/'research_r17/blue_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring after all candidate outputs','github_modified':False}))
