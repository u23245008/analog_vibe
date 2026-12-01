"""Staged Noisy-only teacher refresh and full-output isolated comparisons."""
import sys
from pathlib import Path
import subprocess,json,hashlib
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable);base='r33_joint_delta_wave100';root=R/'research_r34';root.mkdir(exist_ok=True)
def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
def freeze():
 m=json.loads((R/'runs'/base/'inference_complete.json').read_text());e=json.loads((R/'runs'/base/'evaluation.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'] and e['files']==164;hashes={n:hashlib.file_digest((R/'runs'/base/n).open('rb'),'sha256').hexdigest() for n in m['input_files']};p=root/'frozen_37540.json'
 if p.exists():assert json.loads(p.read_text())['hashes']==hashes
 else:p.write_text(json.dumps({'candidate':base,'evaluation':e,'hashes':hashes,'target':3.8,'next_target_after_completion':4.,'provided_clean_policy':'Post-output isolated numeric scoring only','github_modified':False},indent=2))
freeze();call(G,'refresh_reference_r34.py','--scope','sparse');call(C,'refreshed_front_r34.py','--mode','sparse');tag='r34_sparse_public115';call(G,'infer_blue_r17.py','--front','r34_sparse_front115','--base',base,'--tag',tag,'--batch-size','4');call(S,'score_round.py',tag,'--workers','1');call(C,'fusion_r17.py','--base',base,'--expert',tag,'--tag','r34_sparse_fusion');names=[f'r34_sparse_fusion_a{a}_p{p}' for a in [10,25,50] for p in [50,100]];call(S,'score_round.py',*names,'--workers','3');freeze();(root/'sparse_pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Numeric scoring after complete outputs','github_modified':False}))
