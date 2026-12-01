import sys
from pathlib import Path
import subprocess,json,time
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+14400
while not (R/'research_r64/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'train_bandnet_r65.py');call(G,'infer_bandnet_r65.py');call(S,'score_round.py','r65_bandnet','--workers','1');call(C,'r3_context_delta.py','--base','r59_conservative_75','--original-expert','r59_conservative_75','--context-parent','r65_bandnet','--tag','r65_bandnet_delta');tags=[f'r65_bandnet_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(R/'research_r65/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical post-output scoring only; no Clean in learned losses','github_modified':False}))
