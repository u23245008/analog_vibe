import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
call(G,'infer_sb_r15.py','--steps','8','--with-initial')
parents=['r15_sb_ode8','r15_sb_initial98'];call(S,'score_round.py',*[n+s for n in parents for s in ['', '_native']],'--workers','2')
for parent in parents:
 tag=parent+'_fusion';call(C,'r4_decoupled_fusion.py','--base','r11_joint_r11','--expert',parent,'--tag',tag,'--magnitudes','.05','.15','.3','--phases','0','.25','.5','--preserve-rms');names=[f'{tag}_a{a}_p{b}' for a in [5,15,30] for b in [0,25,50]];call(S,'score_round.py',*names,'--workers','3')
(R/'research_r15/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after completed output sets','github_modified':False,'new_external_audio':False}))
