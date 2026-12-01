import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy'
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
for tag,extra in [('r17_dfn3_context',[]),('r17_dfn3_pf',['--pf'])]:
 call(C,'infer_dfn_r17.py','--input',str(data),'--output',str(R/'runs'/tag),*extra);call(S,'score_round.py',tag,'--workers','1');label=tag+'_fusion';call(C,'fusion_r17.py','--expert',tag,'--tag',label,'--magnitudes','.05','.15','.3','--phases','0','.25','.5');call(S,'score_round.py',*[f'{label}_a{a}_p{b}' for a in [5,15,30] for b in [0,25,50]],'--workers','3')
(R/'research_r17/dfn_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Numerical scoring only after completed output sets','github_modified':False}))
