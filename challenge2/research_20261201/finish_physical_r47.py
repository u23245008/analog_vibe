import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+14400
while not ((R/'research_r36/pipeline_complete.json').exists() and (R/'research_r45/pipeline_complete.json').exists()):
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'refresh_reference_r34.py','--scope','train141');call(C,'prepare_physical_r47.py');root=R/'noisy_adaptation_r47';teacher=json.loads((root/'teacher_manifest.json').read_text())
if not teacher['enough_reliable_proxy_examples']:
 (root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'model_training_skipped':'Insufficient reliable Train-Noisy-only physical proxy targets','provided_clean_used_in_learning':False}));raise SystemExit(0)
call(G,'train_physical_r47.py');call(G,'audit_physical_r47.py');m=json.loads((root/'training_manifest.json').read_text())
if m['selected_step']==0:
 (root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'no_improved_Train_only_proxy_checkpoint':True,'provided_clean_used_in_learning':False}));raise SystemExit(0)
call(G,'infer_physical_r47.py');call(S,'score_round.py','r47_student_direct','r47_student_native','--workers','2');call(C,'fusion_r17.py','--base','r38_resolution_fusion_a10_p50','--expert','r47_student_direct','--tag','r47_student_fusion');tags=[f'r47_student_fusion_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*tags,'--workers','3');call(C,'r3_context_delta.py','--base','r38_resolution_fusion_a10_p50','--original-expert','r9_gap_exact','--context-parent','r47_student_direct','--tag','r47_student_delta');tags=[f'r47_student_delta_{m}{s}' for m in ['wave','envelope'] for s in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring only after completed learning and output generation','github_modified':False}))
