import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);base='r33_joint_delta_wave100';deadline=time.time()+7200
while not ((R/'research_r34/sparse_pipeline_complete.json').exists() and (R/'research_r38/pipeline_complete.json').exists()):
 assert time.time()<deadline;time.sleep(3)
if json.loads((R/'research_r38/pipeline_complete.json').read_text())['target_reached']:
 (R/'research_r36').mkdir(exist_ok=True);(R/'research_r36/skipped_for_goal_checkpoint.json').write_text(json.dumps({'skipped':True,'reason':'Earlier controlled experiment reached 3.8 with baseline mean SNR preserved; checkpoint QA takes priority'}));raise SystemExit(0)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(G,'refresh_reference_r34.py','--scope','trusted')
for mode,old in [('blue','r18_expand_public115'),('instrumental','r20_instrumental_public115')]:
 call(C,'refreshed_front_r34.py','--mode',mode);tag=f'r34_{mode}_public115';call(G,'infer_blue_r17.py','--front',f'r34_{mode}_front115','--base',base,'--tag',tag,'--batch-size','4');call(S,'score_round.py',tag,'--workers','1');label=f'r36_{mode}_fusion';call(C,'fusion_r17.py','--base',base,'--expert',tag,'--tag',label);names=[f'{label}_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*names,'--workers','3');call(S,'masked_delta_r35.py','--new',tag,'--original',old,'--base',base,'--tag',f'r36_{mode}_delta')
(R/'research_r36').mkdir(exist_ok=True);(R/'research_r36/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Isolated numerical evaluation after completed outputs','github_modified':False}))
