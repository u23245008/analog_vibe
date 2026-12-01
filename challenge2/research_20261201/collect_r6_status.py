"""Numerical experiment ledger, never audio references or inference choices."""
import sys
from pathlib import Path
import json,hashlib,subprocess
R=Path(__file__).resolve().parent;base='r5_final_merge_envelope100'
baseline=json.loads((R/'runs'/base/'evaluation.json').read_text());rows=[];pending=[]
for d in sorted(list((R/'runs').glob('r6_*'))+list((R/'runs').glob('pcs_*_r6_*'))):
 if not d.is_dir():continue
 p=d/'evaluation.json'
 if p.exists():
  j=json.loads(p.read_text());assert j['files']==164 and j['excluded_files']==0 and j['all_io_checks_passed']
  row={'candidate':d.name,**j,'meets_snr_floor':j['mean_snr_db']>=baseline['mean_snr_db']}
  for file,field in [('fidelity_scores.json','fidelity'),('quality_proxy_stride1.json','quality_proxy')]:
   if (d/file).exists():row[field]=json.loads((d/file).read_text()).get('summary')
  rows.append(row)
 else:pending.append({'candidate':d.name,'wav_count':len(list(d.glob('*.wav'))),'has_complete_manifest':(d/'inference_complete.json').exists()})
rows.sort(key=lambda x:x['mean_pesq_wb'],reverse=True)
qualified=[r for r in rows if r['meets_snr_floor']]
feedback=json.loads((R/'listening_preference.json').read_text())
preferred_eval=json.loads((R/'runs'/feedback['preferred_candidate']/'evaluation.json').read_text())
latest_floor_qualified=[r for r in rows if r['mean_snr_db']>=preferred_eval['mean_snr_db']]
ledger={'date_kst':'2026-11-28','experiment_start_baseline':base,'human_preferred_baseline':feedback['preferred_candidate'],'baseline_evaluation':baseline,'baseline_human_feedback':feedback,'mean_snr_floor_db':baseline['mean_snr_db'],'first_target_mean_pesq_wb':3.6,'target_mean_pesq_wb':3.7,'best_numerical_snr_qualified':qualified[0] if qualified else None,'new_outputs_fully_scored':len(rows),'rows':rows,'unscored_or_probe_folders':pending,'provided_clean_use':'Numerical scoring in separate processes after all 164 output WAVs are complete; not used in inference/training','provided_answer_code_opened':False,'github_modified':False,'source_urls':['https://github.com/merlresearch/tf-locoformer','https://github.com/line/open-universe','https://github.com/Xiaobin-Rong/gap-urgenet'],'status':'Running; do not treat probes as evaluated candidates'}
(R/'round_20261128f.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')
ledger['latest_human_preferred_evaluation']=preferred_eval
ledger['best_with_latest_preferred_snr_preserved']=latest_floor_qualified[0] if latest_floor_qualified else None
(R/'round_20261128f.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')
status=json.loads((R/'current_status.json').read_text());status.update({'new_outputs_fully_scored':len(rows),'current_numeric_best':qualified[0]['candidate'] if qualified else None,'numeric_best_mean_pesq_wb':qualified[0]['mean_pesq_wb'] if qualified else None,'numeric_best_mean_snr_db':qualified[0]['mean_snr_db'] if qualified else None,'first_target_achieved':bool(qualified and qualified[0]['mean_pesq_wb']>=3.6),'target_achieved':bool(qualified and qualified[0]['mean_pesq_wb']>=3.7),'status':'Running new public-model comparisons; human-preferred baseline remains frozen'})
(R/'current_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print(json.dumps({'fully_scored':len(rows),'best':qualified[0]['candidate'] if qualified else None,'P':qualified[0]['mean_pesq_wb'] if qualified else None,'S':qualified[0]['mean_snr_db'] if qualified else None}))
