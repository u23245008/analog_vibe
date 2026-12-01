"""Continue whole-category-held-out learning after R10 finishes; no reference audio imports."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable);G=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
deadline=time.time()+10800
while not (R/'runs/r10_student_consensus/inference_complete.json').exists():
 assert time.time()<deadline
 time.sleep(2)
call(S,'score_round.py','r10_student_native','--workers','2')
measurements=[]
for p in (R/'runs').glob('r10_*/evaluation.json'):
 j=json.loads(p.read_text());measurements.append({'candidate':p.parent.name,**j})
measurements.sort(key=lambda x:x['mean_pesq_wb'],reverse=True)
(R/'noisy_adaptation_r10/comparison_summary.json').write_text(json.dumps(measurements,indent=2))
print(json.dumps({'r10_best':measurements[0]}),flush=True)
if measurements[0]['mean_pesq_wb']>=3.8:
 print('PESQ target reached; R11 automatic training skipped pending quality verification.',flush=True)
else:
 call(G,'smoke_r11.py')
 call(G,'train_r11.py','--steps','192')
 call(G,'audit_r11.py')
 call(G,'infer_r11.py','--training-root','noisy_adaptation_r11','--tag','r11_student')
 tags=['r11_student_direct','r11_student_consensus']
 call(S,'score_round.py',*tags,'r11_student_native','--workers','2')
 for tag in tags:
  call(C,'r6_calibrate_and_fuse.py','--base','r9_consensus_decoupled_a25_p100','--expert',tag)
  names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]]
  call(S,'score_round.py',*names,'--workers','3')
 (R/'noisy_adaptation_r11/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate post-output numerical scoring only','new_speech_generated':False,'github_modified':False}))
