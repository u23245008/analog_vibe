"""Complete the full164-file, Noisy-feature gated reference-free pipeline."""
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import json,time,subprocess,shutil
import soundfile as sf
from r2_tta_pipeline import render_phase
R=Path(__file__).resolve().parent;PY=Path(sys.executable);BASE='pcs_25_new_cleanmel_L_map_basephase25'

def main():
 subset=json.loads((R/'runs/r2_shared35_subset/noisy/inference_complete.json').read_text());eligible=set(subset['input_files']);assert subset['provided_clean_used_in_inference'] is False
 for p in ['r2_shared35_base_partial','r2_shared35_cm_partial']:
  while not (R/'runs'/p/'inference_complete.json').exists():time.sleep(2)
  m=json.loads((R/'runs'/p/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False and set(m['input_files'])==eligible
 names=json.loads((R/'runs'/BASE/'inference_complete.json').read_text())['input_files'];assert len(names)==164
 for tag,old,new in [('r2_shared35_base','pcs_25_dpdf_mix10','r2_shared35_base_partial'),('r2_shared35_cm','cleanmel_L_map','r2_shared35_cm_partial')]:
  out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
  for n in names:
   src=R/'runs'/(new if n in eligible else old)/n;dest=out/n;shutil.copy2(src,dest);a=sf.info(src);b=sf.info(R/'runs'/BASE/n);assert (a.frames,a.channels,a.samplerate)==(b.frames,b.channels,b.samplerate)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[old,new],'selection':'Noisy-only coherent-noise eligibility, not evaluation scores','eligible_count':len(eligible),'provided_clean_used_for_selection':False},indent=2))
 render_phase('r2_shared35_base','r2_shared35_balanced_pre',extra_name='r2_shared35_cm')
 subprocess.run([str(PY),str(R/'contrast_candidates.py'),'--base','r2_shared35_balanced_pre','--strengths','.1','.25','.4'],check=True)
 outputs=[]
 for strength in [10,25,40]:
  tag=f'pcs_{strength}_r2_shared35_balanced_pre';out=R/'runs'/tag
  # Exact original fallback for every unmatched input; independent of numerical scores.
  for n in names:
   if n not in eligible:shutil.copy2(R/'runs'/BASE/n,out/n)
  p=out/'inference_complete.json';m=json.loads(p.read_text());m.update({'fallback_unmatched_to_baseline':BASE,'fallback_exact_PCM_copy':True,'eligible_count':len(eligible),'selection_rule':'Noisy-only correlation >=0.35 with at least2 other input recordings','provided_clean_used_for_selection':False});p.write_text(json.dumps(m,indent=2));outputs.append(tag)
 subprocess.run(['C:/Users/solar/AppData/Local/Programs/Python/Python313/python.exe',str(R/'score_round.py'),*outputs],check=True)
if __name__=='__main__':main()
