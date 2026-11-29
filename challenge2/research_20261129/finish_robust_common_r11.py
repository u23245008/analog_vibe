import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+10800
while not (R/'runs/r11_student_consensus/inference_complete.json').exists():
 assert time.time()<deadline
 time.sleep(2)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
call(G,'infer_robust_common_r11.py')
tags=['r11_common_original_public']+['r11_common_'+mode+'_'+kind for kind in ['public','student'] for mode in ['u1','u3']];call(S,'score_round.py',*tags,'--workers','2')
for tag in tags:
 label=tag+'_blend';call(C,'r4_decoupled_fusion.py','--base','r9_consensus_decoupled_a25_p100','--expert',tag,'--tag',label,'--magnitudes','.1','.25','--phases','.5','1','--preserve-rms');names=[label+'_a'+str(a)+'_p'+str(b) for a in [10,25] for b in [50,100]];call(S,'score_round.py',*names,'--workers','3')
(R/'noisy_adaptation_r11/robust_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after each complete output set was saved','github_modified':False}))
