import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+7200
while not (R/'research_r24/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'rate_ensemble_r27.py');call(S,'score_round.py','r27_gap_rate110','--workers','1');call(C,'r3_context_delta.py','--base','r26_complement_a25_p100','--original-expert','r9_gap_exact','--context-parent','r27_gap_rate110','--tag','r27_rate_delta');names=[f'r27_rate_delta_{m}{s}' for m in ['wave','envelope'] for s in [25,50,100]];call(S,'score_round.py',*names,'--workers','3');(R/'research_r27').mkdir(exist_ok=True);(R/'research_r27/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Post-complete-output numeric scoring only','github_modified':False}))
