import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+10800
while not (R/'research_r12/pipeline_complete.json').exists():
 assert time.time()<deadline
 time.sleep(2)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
for script in ['smoke_ssl_r13.py','train_ssl_r13.py','audit_ssl_r13.py','infer_ssl_r13.py']:call(G,script)
call(S,'score_round.py','r13_student_direct','r13_student_native','--workers','2')
call(C,'r4_decoupled_fusion.py','--base','r9_consensus_decoupled_a25_p100','--expert','r13_student_direct','--tag','r13_original_fusion','--magnitudes','.1','.25','--phases','.5','1','--preserve-rms')
for alpha in [10,25]:
 for beta in [50,100]:call(S,'combine_routes_r11.py','--matched','r11_joint_r11','--unmatched','r13_original_fusion_a'+str(alpha)+'_p'+str(beta),'--tag','r13_joint_a'+str(alpha)+'_p'+str(beta))
names=['r13_original_fusion_a'+str(a)+'_p'+str(b) for a in [10,25] for b in [50,100]]+['r13_joint_a'+str(a)+'_p'+str(b) for a in [10,25] for b in [50,100]];call(S,'score_round.py',*names,'--workers','3')
call(C,'r3_context_delta.py','--base','r11_joint_r11','--original-expert','r11_student_direct','--context-parent','r13_student_direct','--tag','r13_semantic_delta');names=['r13_semantic_delta_'+m+str(v) for m in ['wave','envelope'] for v in [25,50,100]];call(S,'score_round.py',*names,'--workers','3')
(R/'noisy_adaptation_r13/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after all outputs were saved','github_modified':False,'report_or_submission_documents_written':False}))
