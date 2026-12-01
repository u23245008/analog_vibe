import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);base='r33_joint_delta_wave100';deadline=time.time()+7200
while not ((R/'research_r34/sparse_pipeline_complete.json').exists() and (R/'runs/r38_resolution_front115/inference_complete.json').exists()):
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
tag='r38_resolution_public115';call(G,'infer_blue_r17.py','--front','r38_resolution_front115','--base',base,'--tag',tag,'--batch-size','4');call(S,'score_round.py',tag,'--workers','1');label='r38_resolution_fusion';call(C,'fusion_r17.py','--base',base,'--expert',tag,'--tag',label);names=[f'{label}_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*names,'--workers','3');call(S,'masked_delta_r35.py','--new',tag,'--original','r18_expand_public115','--base',base,'--tag','r38_resolution_delta');names+=[tag]+[f'r38_resolution_delta_{m}{s}' for m in ['wave','envelope'] for s in [25,50,100]];rows=[{'candidate':n,**json.loads((R/'runs'/n/'evaluation.json').read_text())} for n in names];minimum=json.loads((R/'runs'/base/'evaluation.json').read_text())['mean_snr_db'];eligible=[d for d in rows if d['mean_snr_db']>=minimum];best=max(eligible,key=lambda d:d['mean_pesq_wb']) if eligible else None
(R/'research_r38/pipeline_complete.json').write_text(json.dumps({'complete':True,'best':best,'target_reached':bool(best and best['mean_pesq_wb']>=3.8),'provided_clean_use':'Post-output isolated numeric scoring only','github_modified':False},indent=2))
