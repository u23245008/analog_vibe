import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);base='r38_resolution_fusion_a10_p50';deadline=time.time()+10800
while not ((R/'noisy_only_cache/train_gap_native_r34/trusted_complete.json').exists() and (R/'research_r40/pipeline_complete.json').exists() and (R/'runs/r44_huber_front115/inference_complete.json').exists()):
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
tag='r44_huber_public115';call(G,'infer_blue_r17.py','--front','r44_huber_front115','--base',base,'--tag',tag,'--batch-size','4');call(S,'score_round.py',tag,'--workers','1');label='r44_huber_fusion';call(C,'fusion_r17.py','--base',base,'--expert',tag,'--tag',label);names=[f'{label}_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*names,'--workers','3');call(S,'masked_delta_r35.py','--new',tag,'--original','r38_resolution_public115','--base',base,'--tag','r44_huber_delta');(R/'research_r44/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Post-output separate numeric scoring only','github_modified':False}))
