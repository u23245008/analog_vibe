import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+18000
while not (R/'noisy_adaptation_r60/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'context_variation_r61.py');call(S,'score_round.py','r61_context4096','--workers','1');call(C,'r3_context_delta.py','--base','r59_conservative_75','--original-expert','r49_original','--context-parent','r61_context4096','--tag','r61_context_delta');tags=[f'r61_context_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(R/'research_r61').mkdir(exist_ok=True);(R/'research_r61/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Scoring only after all outputs complete','github_modified':False}))
