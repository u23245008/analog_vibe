"""Wait for learning, audit weights, infer all outputs, then score separately."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable);G=Path(sys.executable);deadline=time.time()+14400
while True:
 p=R/'noisy_adaptation_r10/training_manifest.json'
 try:m=json.loads(p.read_text()) if p.exists() else {}
 except json.JSONDecodeError:m={}
 if m.get('complete'):break
 assert time.time()<deadline
 time.sleep(1)
for script in ['audit_r10.py','infer_r10.py']:subprocess.run([str(G),script],check=True)
tags=['r10_student_direct','r10_student_consensus'];subprocess.run([str(S),'score_round.py',*tags,'r10_student_native','--workers','2'],check=True)
for tag in tags:
 subprocess.run([str(C),'r6_calibrate_and_fuse.py','--base','r9_consensus_decoupled_a25_p100','--expert',tag],check=True)
 names=[tag+'_calibrated100']+[tag+'_'+mode+str(v) for mode in ['wave','magnitude','envelope','suppress'] for v in [10,25,50]];subprocess.run([str(S),'score_round.py',*names,'--workers','3'],check=True)
(R/'noisy_adaptation_r10/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Post-output numerical scoring only, in separate processes','github_modified':False,'submission_documents_written':False}))
