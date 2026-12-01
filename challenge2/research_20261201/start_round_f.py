"""Record human preference and an experiment plan, never audio references."""
import sys
from pathlib import Path
import json, shutil
R=Path(__file__).resolve().parent
for n in ['current_status','listening_preference']:
 p=R/(n+'.json'); b=R/(n+'_before_20261128f.json')
 if p.exists() and not b.exists(): shutil.copyfile(p,b)
base='r5_final_merge_envelope100'
e=json.loads((R/'runs'/base/'evaluation.json').read_text())
feedback={'date_kst':'2026-11-28','preferred_candidate':base,'mean_pesq_wb':e['mean_pesq_wb'],'mean_snr_db':e['mean_snr_db'],'user_feedback':'New 3.5553 is better','scope':'User compared three Noisy/baseline/candidate clips in listening_20261128e_3pairs; not all 164 files','comparison_baseline':'r5_post_tilt_25_-300'}
(R/'listening_preference.json').write_text(json.dumps(feedback,indent=2),encoding='utf-8')
status={'date_kst':'2026-11-28','working_baseline':base,'baseline_mean_pesq_wb':e['mean_pesq_wb'],'baseline_mean_snr_db':e['mean_snr_db'],'first_target_mean_pesq_wb':3.6,'target_mean_pesq_wb':3.7,'target_achieved':False,'first_target_achieved':False,'files_per_evaluation':164,'provided_clean_use':'Post-output numerical scoring only','provided_answer_code_opened':False,'github_modified_this_round':False,'human_listening_feedback':feedback,'status':'Round f running; new human-preferred baseline frozen','details':'round_20261128f.json'}
(R/'current_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
(R/'round_20261128f.json').write_text(json.dumps({'baseline':feedback,'snr_floor_db':e['mean_snr_db'],'target_mean_pesq_wb':3.7,'first_target_mean_pesq_wb':3.6,'planned_methods':['STFT lattice shift averaging of frozen TF-Locoformer','Model-disagreement bounded spectral suppression and phase consensus','Independent public generative restoration comparison if backend permits'],'status':'running','provided_clean_use':'Only scoring after completed outputs','github_modified':False},indent=2),encoding='utf-8')
print(json.dumps(feedback))
