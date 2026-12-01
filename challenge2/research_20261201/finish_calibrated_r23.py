import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+7200
while not (R/'runs/r22_wiener_public100/inference_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
tag='r23_calibrated_public100';call(G,'infer_blue_r17.py','--front','r23_calibrated_front100','--tag',tag,'--batch-size','2');call(S,'score_round.py',tag,'--workers','1');label=tag+'_fusion';call(C,'fusion_r17.py','--expert',tag,'--tag',label);names=[f'{label}_a{a}_p{b}' for a in [10,25,50] for b in [50,100]];call(S,'score_round.py',*names,'--workers','3');priorities=[]
for name in names:
 out=name+'_priority';call(S,'combine_routes_r11.py','--matched','r11_joint_r11','--unmatched',name,'--tag',out);priorities.append(out)
call(S,'score_round.py',*priorities,'--workers','3');(R/'research_r23/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after completed output sets','github_modified':False}))
