import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);root=R/'noisy_adaptation_r60';deadline=time.time()+14400
while not (root/'teacher_manifest.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
if not (root/'training_manifest.json').exists():call(G,'train_conditioned_r60.py')
assert json.loads((root/'training_manifest.json').read_text())['complete'], 'Incomplete training requires explicit checkpoint resume'
call(G,'audit_conditioned_r60.py');m=json.loads((root/'training_manifest.json').read_text())
if m['selected_step']==0:
 (root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'no_improved_Train_only_proxy_checkpoint':True,'provided_clean_used_in_training':False,'github_modified':False}));raise SystemExit(0)
call(G,'infer_conditioned_r60.py');call(S,'score_round.py','r60_student_direct','r60_student_native','--workers','2');base='r59_conservative_75';call(C,'fusion_r17.py','--base',base,'--expert','r60_student_direct','--tag','r60_student_fusion');tags=[f'r60_student_fusion_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*tags,'--workers','3');call(C,'r3_context_delta.py','--base',base,'--original-expert','r11_student_native','--context-parent','r60_student_native','--tag','r60_student_delta');tags=[f'r60_student_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring after completed learning and output generation','github_modified':False}))
