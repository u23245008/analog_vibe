"""Use the Noisy-only learned change when no shared-noise reference is reliable."""
import sys
from pathlib import Path
import json,shutil,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);base='r52_consensus_f50';route=json.loads((R/'runs/r38_resolution_front115/inference_complete.json').read_text());names=sorted(route['input_files']);eligible=set(names)-set(route['eligible_files']);assert route['complete'] and not route['provided_clean_used_in_inference'];parents=[base,'r47_student_direct','r9_gap_exact']
for p in parents:
 m=json.loads((R/'runs'/p/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names)
for tag,expert in [('r53_unmatched_new','r47_student_direct'),('r53_unmatched_original','r9_gap_exact')]:
 out=R/'runs'/tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:shutil.copyfile(R/'runs'/(expert if n in eligible else base)/n,out/n)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'eligible_files':sorted(eligible),'parents':parents,'routing':'Only absence of content-based independent Train-Noisy noise match; no file metric, filename, speaker or noise label used','fixed_global_recipe':True},indent=2))
subprocess.run([str(C),'r3_context_delta.py','--base',base,'--original-expert','r53_unmatched_original','--context-parent','r53_unmatched_new','--tag','r53_unmatched_delta'],check=True,cwd=R);tags=[f'r53_unmatched_delta_{m}{a}' for m in ['wave','envelope'] for a in [25,50,100]];subprocess.run([str(S),'score_round.py',*tags,'--workers','3'],check=True,cwd=R);subprocess.run([str(S),'cohort_scores_r41.py',*tags,'--base',base],check=True,cwd=R);(R/'research_r53').mkdir(exist_ok=True);(R/'research_r53/pipeline_complete.json').write_text(json.dumps({'complete':True,'github_modified':False,'source':'Existing post-complete Noisy-only outputs; no extra training after heldout scores','eligible_files':len(eligible)}))
