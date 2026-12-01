import sys
from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+3600
while not (R/'runs/r40_loco_delta_envelope50/quality_proxy_stride1.json').exists():
 assert time.time()<deadline;time.sleep(3)
subprocess.run([str(C),'quality_guard_r50.py'],cwd=R,check=True);tags=[f'r50_quality_guard_w{w}' for w in [5,10,20]];subprocess.run([str(S),'score_round.py',*tags,'--workers','3'],cwd=R,check=True);subprocess.run([str(S),'cohort_scores_r41.py',*tags,'--base','r11_joint_r11'],cwd=R,check=True);(R/'research_r50/pipeline_complete.json').write_text(json.dumps({'complete':True,'github_modified':False}))
