"""Bounded difference transfer with a Noisy-only eligibility mask, no score routing."""
import sys
from pathlib import Path
import subprocess,argparse,json,shutil
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
def main():
 p=argparse.ArgumentParser();p.add_argument('--new',required=True);p.add_argument('--original',required=True);p.add_argument('--base',default='r33_joint_delta_wave100');p.add_argument('--tag',required=True);a=p.parse_args();assert all(Path(n).name==n for n in [a.new,a.original,a.base,a.tag]);ms=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [a.new,a.original,a.base]];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in ms);names=sorted(ms[0]['input_files']);assert all(set(m['input_files'])==set(names) for m in ms);eligible=set(ms[0]['eligible_files']);masktag=a.tag+'_original_masked';out=R/'runs'/masktag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:shutil.copyfile(R/'runs'/(a.original if name in eligible else a.base)/name,out/name)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':sorted(eligible),'parents':[a.original,a.base,a.new],'method':'Noisy-derived new eligibility mask, original neural expert within route, unchanged baseline outside; intermediate','reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2))
 subprocess.run([str(C),'r3_context_delta.py','--base',a.base,'--original-expert',masktag,'--context-parent',a.new,'--tag',a.tag],check=True,cwd=R);tags=[f'{a.tag}_{m}{s}' for m in ['wave','envelope'] for s in [25,50,100]];subprocess.run([str(S),'score_round.py',*tags,'--workers','3'],check=True,cwd=R)
if __name__=='__main__':main()
