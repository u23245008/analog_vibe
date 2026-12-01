import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'neural_fusion_r64.py');call(S,'score_round.py','r64_neural_fusion','--workers','1');base='r59_conservative_75';call(C,'fusion_r17.py','--base',base,'--expert','r64_neural_fusion','--tag','r64_neural_fusion_blend');tags=[f'r64_neural_fusion_blend_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*tags,'--workers','3');call(C,'r3_context_delta.py','--base',base,'--original-expert',base,'--context-parent','r64_neural_fusion','--tag','r64_neural_delta');tags=[f'r64_neural_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(R/'research_r64/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after every output exists','github_modified':False}))
