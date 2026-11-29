import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+3600
while not (R/'runs/r15_sb_ode8/inference_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
call(G,'sb_warm_r16.py');parent='r16_sb_warm50_ode4';call(S,'score_round.py',parent,parent+'_native','--workers','2');tag='r16_sb_warm_fusion';call(C,'r4_decoupled_fusion.py','--base','r11_joint_r11','--expert',parent,'--tag',tag,'--magnitudes','.1','.25','.5','--phases','0','.25','--preserve-rms');names=[f'{tag}_a{a}_p{b}' for a in [10,25,50] for b in [0,25]];call(S,'score_round.py',*names,'--workers','3')
root=R/'research_r16';root.mkdir(exist_ok=True);(root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after all outputs','github_modified':False}))
