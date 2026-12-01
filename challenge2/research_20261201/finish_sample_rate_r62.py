import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+21600
while True:
 if (R/'research_r61/pipeline_complete.json').exists():
  m=json.loads((R/'noisy_adaptation_r60/training_manifest.json').read_text())
  if m['selected_step']==0 or (R/'noisy_adaptation_r60/heldout/comparison.json').exists():break
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'sample_rate_view_r62.py');call(S,'score_round.py','r62_model_rate24k','--workers','1');call(C,'r3_context_delta.py','--base','r59_conservative_75','--original-expert','r49_original','--context-parent','r62_model_rate24k','--tag','r62_model_rate_delta');tags=[f'r62_model_rate_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];call(S,'score_round.py',*tags,'--workers','3');(R/'research_r62').mkdir(exist_ok=True);(R/'research_r62/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Post-complete-output numerical scoring only','github_modified':False}))
