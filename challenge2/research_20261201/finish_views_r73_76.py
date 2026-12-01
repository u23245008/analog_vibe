"""Finish completed-view comparisons; references only enter separate scorers."""
import sys
from pathlib import Path
import json,subprocess,sys,time,argparse
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
def main():
 p=argparse.ArgumentParser();p.add_argument('--round',type=int,choices=[73,76,80],required=True);a=p.parse_args();k=a.round;parent={73:'r73_conditioned_grid',76:'r76_model_rate32k',80:'r80_whitened'}[k];base='r73_view_delta_envelope50' if k==80 else 'r72_joint_wave_q50_level50';original='r4_grid_urgent' if k==73 else 'r49_original';deadline=time.time()+7200
 while not (R/'runs'/parent/'inference_complete.json').exists():
  assert time.time()<deadline;time.sleep(3)
 def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
 call(C,'r3_context_delta.py','--base',base,'--original-expert',original,'--context-parent',parent,'--tag',f'r{k}_view_delta')
 call(C,'fusion_r17.py','--base',base,'--expert',parent,'--tag',f'r{k}_fusion','--magnitudes','.1','.25','--phases','.25','.5')
 tags=[parent]+[f'r{k}_view_delta_{m}{s}' for m in ['wave','envelope'] for s in [25,50,100]]+[f'r{k}_fusion_a{s}_p{p}' for s in [10,25] for p in [25,50]]
 call(S,'score_round.py',*tags,'--workers','3');root=R/f'research_r{k}';root.mkdir(exist_ok=True);(root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Isolated post-output numerical scoring only','candidates':tags,'github_modified':False}))
if __name__=='__main__':main()
