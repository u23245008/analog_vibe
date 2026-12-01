import sys
from pathlib import Path
import subprocess,time,json
R=Path(__file__).resolve().parent;S=Path(sys.executable);deadline=time.time()+7200
while not (R/'research_r34/sparse_pipeline_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
subprocess.run([str(S),'masked_delta_r35.py','--new','r34_sparse_public115','--original','r29_sparse_public115','--tag','r35_sparse_delta'],check=True,cwd=R);(R/'research_r34/sparse_delta_complete.json').write_text(json.dumps({'complete':True,'github_modified':False}))
