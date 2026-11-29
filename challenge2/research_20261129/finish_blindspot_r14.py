import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+10800
while not (R/'runs/r13_student_direct/inference_complete.json').exists():
 assert time.time()<deadline
 time.sleep(2)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
for script in ['train_blindspot_r14.py','audit_blindspot_r14.py','infer_blindspot_r14.py']:call(G,script)
call(S,'score_round.py','r14_student_direct','r14_student_native','--workers','2')
call(C,'r4_decoupled_fusion.py','--base','r9_consensus_decoupled_a25_p100','--expert','r14_student_direct','--tag','r14_original_fusion','--magnitudes','.1','.25','--phases','.5','1','--preserve-rms')
for alpha in [10,25]:
 for beta in [50,100]:call(S,'combine_routes_r11.py','--matched','r11_joint_r11','--unmatched','r14_original_fusion_a'+str(alpha)+'_p'+str(beta),'--tag','r14_joint_a'+str(alpha)+'_p'+str(beta))
names=['r14_original_fusion_a'+str(a)+'_p'+str(b) for a in [10,25] for b in [50,100]]+['r14_joint_a'+str(a)+'_p'+str(b) for a in [10,25] for b in [50,100]];call(S,'score_round.py',*names,'--workers','3')
call(C,'r3_context_delta.py','--base','r11_joint_r11','--original-expert','r11_student_direct','--context-parent','r14_student_direct','--tag','r14_semantic_delta');names=['r14_semantic_delta_'+m+str(v) for m in ['wave','envelope'] for v in [25,50,100]];call(S,'score_round.py',*names,'--workers','3')
(R/'noisy_adaptation_r14/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after all outputs were saved','github_modified':False,'report_or_submission_documents_written':False}))
