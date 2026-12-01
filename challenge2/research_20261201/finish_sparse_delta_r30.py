"""Transfer neural improvement only on the Noisy-selected sparse reference route."""
import sys
from pathlib import Path
import subprocess,time,json,shutil
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);deadline=time.time()+7200;new='r29_sparse_public115';base='r26_complement_a25_p100';original='r9_gap_exact';masktag='r30_sparse_original_masked'
while not (R/'runs'/new/'inference_complete.json').exists():
 assert time.time()<deadline;time.sleep(3)
m=json.loads((R/'runs'/new/'inference_complete.json').read_text());bm=json.loads((R/'runs'/base/'inference_complete.json').read_text());om=json.loads((R/'runs'/original/'inference_complete.json').read_text());assert all(v['complete'] and not v['provided_clean_used_in_inference'] for v in [m,bm,om]);names=sorted(m['input_files']);assert set(names)==set(bm['input_files'])==set(om['input_files']);eligible=set(m['eligible_files']);out=R/'runs'/masktag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
for name in names:shutil.copyfile(R/'runs'/(original if name in eligible else base)/name,out/name)
(out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,original,'r29_sparse_front115'],'eligible_files':sorted(eligible),'method':'Unaltered original neural estimate on sparse Noisy-only eligible route, baseline otherwise; intermediate for bounded difference transfer','reference_gain_or_time_fitted':False,'fixed_global_recipe':True},indent=2))
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
call(C,'r3_context_delta.py','--base',base,'--original-expert',masktag,'--context-parent',new,'--tag','r30_sparse_delta');names=[f'r30_sparse_delta_{m}{s}' for m in ['wave','envelope'] for s in [25,50,100]];call(S,'score_round.py',*names,'--workers','3');(R/'research_r30').mkdir(exist_ok=True);(R/'research_r30/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Post-complete-output numeric scoring only','github_modified':False}))
