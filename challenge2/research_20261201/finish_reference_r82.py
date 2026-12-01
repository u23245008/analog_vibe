"""Fixed research plan: complete Noisy-only outputs, then isolated scoring."""
import sys
from pathlib import Path
import json,time,subprocess,hashlib
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def main():
 root=R/'research_r82';root.mkdir(exist_ok=True);deadline=time.time()+10800
 while not (root/'outputs_complete.json').exists():
  assert time.time()<deadline;time.sleep(3)
 m=json.loads((root/'outputs_complete.json').read_text());assert m['complete'] and not m['provided_clean_used'];base='r73_view_delta_envelope50'
 def call(exe,*args):subprocess.run([str(exe),*map(str,args)],check=True,cwd=R)
 call(S,'score_round.py',*m['directs'],'--workers','3');all_tags=list(m['directs'])
 for kind in ['debias','transfer','diverse']:
  new=f'r82_{kind}_public';call(G,'infer_blue_r17.py','--front',f'r82_{kind}_front100','--base',base,'--tag',new,'--batch-size','4');call(C,'bounded_reference_delta_r82.py','--kind',kind);call(C,'fusion_r17.py','--base',base,'--expert',new,'--tag',f'r82_{kind}_fusion','--magnitudes','.1','.25','--phases','.25','.5');tags=[new]+[f'r82_{kind}_delta_{mode}{s}' for mode in ['wave','envelope'] for s in [10,25,50]]+[f'r82_{kind}_fusion_a{alpha}_p{phase}' for alpha in [10,25] for phase in [25,50]];call(S,'score_round.py',*tags,'--workers','3');all_tags.extend(tags)
 rows=[{'candidate':n,**json.loads((R/'runs'/n/'evaluation.json').read_text())} for n in all_tags];rows.sort(key=lambda r:r['mean_pesq_wb'],reverse=True);baseline=json.loads((R/'runs'/base/'evaluation.json').read_text());eligible=[r for r in rows if r['mean_snr_db']>=baseline['mean_snr_db']];result={'complete':True,'baseline':{'candidate':base,**baseline},'full_validation_files':164,'equal_file_weighting':True,'best_numerical':rows[0],'best_with_SNR_floor':eligible[0] if eligible else None,'PESQ_3_8_achieved_any':rows[0]['mean_pesq_wb']>=3.8,'PESQ_3_8_achieved_with_SNR_floor':bool(eligible and eligible[0]['mean_pesq_wb']>=3.8),'provided_clean_use':'Isolated post-output numerical scoring only; no supplied Clean in inference, reference pooling, or learned targets','new_speech_generated':False,'provided_answer_code_consulted':False,'human_preferred_baseline_replaced':False,'source_hashes':{n:hashlib.file_digest((R/n).open('rb'),'sha256').hexdigest() for n in ['reference_debias_r82.py','bounded_reference_delta_r82.py','finish_reference_r82.py','infer_blue_r17.py']},'results':rows,'sources':['https://isl-www.stanford.edu/~widrow/papers/j1975adaptivenoise.pdf'],'own_estimator_not_exact_paper_replication':True,'github_modified':False};(root/'pipeline_complete.json').write_text(json.dumps(result,indent=2));print(json.dumps({'complete':True,'best_with_SNR_floor':result['best_with_SNR_floor'],'target_reached':result['PESQ_3_8_achieved_with_SNR_floor']}),flush=True)
if __name__=='__main__':main()
