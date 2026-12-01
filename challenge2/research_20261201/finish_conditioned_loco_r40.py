import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'conditioned_loco_r40.py');call(S,'score_round.py','r40_conditioned_loco','--workers','1');call(C,'fusion_r17.py','--base','r38_resolution_fusion_a10_p50','--expert','r40_conditioned_loco','--tag','r40_loco_fusion');names=[f'r40_loco_fusion_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*names,'--workers','3');call(S,'masked_delta_r35.py','--new','r40_conditioned_loco','--original','r4_loco_dns','--base','r38_resolution_fusion_a10_p50','--tag','r40_loco_delta');(R/'research_r40').mkdir(exist_ok=True);(R/'research_r40/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Isolated post-output numeric scoring only','github_modified':False}))
