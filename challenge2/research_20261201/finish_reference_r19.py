import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+7200
while not (R/'research_r18/spatial_pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
for script in ['train_reference_r19.py','audit_reference_r19.py','infer_reference_r19.py']:call(G,script)
call(S,'score_round.py','r19_student_direct','r19_student_native','--workers','2')
call(C,'r4_decoupled_fusion.py','--base','r9_consensus_decoupled_a25_p100','--expert','r19_student_direct','--tag','r19_original_fusion','--magnitudes','.1','.25','--phases','.5','1','--preserve-rms');names=[]
for a in [10,25]:
 for b in [50,100]:
  tag=f'r19_joint_a{a}_p{b}';call(S,'combine_routes_r11.py','--matched','r11_joint_r11','--unmatched',f'r19_original_fusion_a{a}_p{b}','--tag',tag);names.append(tag)
call(S,'score_round.py',*names,'--workers','3')
call(C,'r3_context_delta.py','--base','r17_blue_priority115','--original-expert','r11_student_direct','--context-parent','r19_student_direct','--tag','r19_reference_delta');names=[f'r19_reference_delta_{mode}{s}' for mode in ['wave','envelope'] for s in [25,50,100]];call(S,'score_round.py',*names,'--workers','3');(R/'noisy_adaptation_r19/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scorer after all outputs','github_modified':False}))
