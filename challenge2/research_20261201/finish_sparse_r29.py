import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+7200
while not (R/'research_r24/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
base='r26_complement_a25_p100';tag='r29_sparse_public115';call(G,'infer_blue_r17.py','--front','r29_sparse_front115','--tag',tag,'--base',base,'--batch-size','2');call(S,'score_round.py',tag,'--workers','1');call(C,'fusion_r17.py','--base',base,'--expert',tag,'--tag','r29_sparse_fusion');names=[f'r29_sparse_fusion_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*names,'--workers','3');(R/'research_r29/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numeric scoring only after outputs complete','github_modified':False}))
