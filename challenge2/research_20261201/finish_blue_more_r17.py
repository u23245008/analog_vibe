import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
for strength,model in [('75','public'),('115','public'),('100','student')]:
 call(G,'infer_blue_r17.py','--strength',strength,'--model',model);tag='r17_blue_'+model+strength;call(S,'score_round.py',tag,'--workers','1');label=tag+'_fusion';call(C,'fusion_r17.py','--expert',tag,'--tag',label);call(S,'score_round.py',*[f'{label}_a{a}_p{b}' for a in [10,25,50] for b in [50,100]],'--workers','3')
(R/'research_r17/blue_more_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Numerical scoring only after completed output sets','github_modified':False}))
