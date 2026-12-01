import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+14400
while not (R/'research_r51/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'conditioned_variation_r49.py','--mode','polarity');call(S,'score_round.py','r49_polarity','--workers','1');call(C,'r3_context_delta.py','--base','r40_loco_delta_envelope50','--original-expert','r49_original','--context-parent','r49_polarity','--tag','r56_polarity_delta');tags=[f'r56_polarity_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(R/'research_r56').mkdir(exist_ok=True);(R/'research_r56/pipeline_complete.json').write_text(json.dumps({'complete':True,'github_modified':False,'provided_clean_use':'Separate numerical scoring after all outputs complete','human_preferred_baseline':'r40_loco_delta_envelope50'}))
