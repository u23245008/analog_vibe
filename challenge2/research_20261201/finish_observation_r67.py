import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+21600
while not ((R/'research_r62/pipeline_complete.json').exists() and (R/'research_r66/pipeline_complete.json').exists()):
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'observation_refine_r67.py');call(S,'score_round.py','r67_observation_refine10','--workers','1');base='r59_conservative_75';call(C,'r3_context_delta.py','--base',base,'--original-expert',base,'--context-parent','r67_observation_refine10','--tag','r67_observation_delta');tags=[f'r67_observation_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(R/'research_r67').mkdir(exist_ok=True);(R/'research_r67/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate post-complete-output numerical scoring only','github_modified':False}))
