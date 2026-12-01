import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
for front,tag in [('r18_mvdr_front100','r18_mvdr_public100'),('r18_expand_front115','r18_expand_public115')]:
 call(G,'infer_blue_r17.py','--front',front,'--tag',tag);call(S,'score_round.py',tag,'--workers','1');label=tag+'_fusion';call(C,'fusion_r17.py','--expert',tag,'--tag',label);names=[f'{label}_a{a}_p{b}' for a in [10,25,50] for b in [50,100]];call(S,'score_round.py',*names,'--workers','3');priorities=[]
 for name in names:
  out=name+'_priority';call(S,'combine_routes_r11.py','--matched','r11_joint_r11','--unmatched',name,'--tag',out);priorities.append(out)
 call(S,'score_round.py',*priorities,'--workers','3')
(R/'research_r18/spatial_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Isolated numerical scoring only after complete output sets','github_modified':False}))
