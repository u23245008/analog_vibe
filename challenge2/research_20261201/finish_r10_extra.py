"""Evaluate bounded learned corrections after R10 full output completion."""
import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;S=Path(sys.executable);C=Path(sys.executable);deadline=time.time()+10800
while not (R/'noisy_adaptation_r10/pipeline_complete.json').exists():
 assert time.time()<deadline
 time.sleep(2)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
call(C,'r3_context_delta.py','--base','r9_consensus_decoupled_a25_p100','--original-expert','r9_gap_exact','--context-parent','r10_student_direct','--tag','r10_learned_delta')
names=['r10_learned_delta_'+mode+str(v) for mode in ['wave','envelope'] for v in [25,50,100]]
call(S,'score_round.py',*names,'--workers','2')
call(C,'r4_decoupled_fusion.py','--base','r9_consensus_decoupled_a25_p100','--expert','r10_student_consensus','--tag','r10_learned_decoupled','--magnitudes','0.1','0.25','--phases','0.5','1','--preserve-rms')
names=['r10_learned_decoupled_a'+str(a)+'_p'+str(b) for a in [10,25] for b in [50,100]]
call(S,'score_round.py',*names,'--workers','2')
(R/'noisy_adaptation_r10/extra_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate scoring only after full candidate output sets were saved','github_modified':False}))
