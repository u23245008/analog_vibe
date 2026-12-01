import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+14400
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(C,'generic_front_r57.py')
while not (R/'research_r56/pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
base='r40_loco_delta_envelope50';tag='r57_generic_public115';call(G,'infer_blue_r17.py','--front','r57_generic_front115','--base',base,'--tag',tag,'--batch-size','4');call(S,'score_round.py',tag,'--workers','1');call(C,'fusion_r17.py','--base',base,'--expert',tag,'--tag','r57_generic_fusion');tags=[f'r57_generic_fusion_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*tags,'--workers','3');call(S,'masked_delta_r35.py','--new',tag,'--original','r49_original','--base',base,'--tag','r57_generic_delta');(R/'research_r57/pipeline_complete.json').write_text(json.dumps({'complete':True,'github_modified':False,'provided_clean_use':'Separate post-output numerical scoring only','query_match_cache_used':False,'query_metadata_used_in_inference':False}))
