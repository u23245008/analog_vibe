import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],cwd=R,check=True)
call(G,'flow_warm_r48.py');call(S,'score_round.py','r48_flow_warm10','--workers','2');call(C,'fusion_r17.py','--base','r38_resolution_fusion_a10_p50','--expert','r48_flow_warm10','--tag','r48_flow_fusion');tags=[f'r48_flow_fusion_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*tags,'--workers','3');(R/'research_r48/pipeline_complete.json').write_text(json.dumps({'complete':True,'github_modified':False,'provided_clean_use':'Isolated scoring after all outputs complete'}))
