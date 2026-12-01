"""Completed experimental measurements and limits, not a submission report."""
import sys
from pathlib import Path
import json,hashlib,datetime,statistics,math
R=Path(__file__).resolve().parent

def main():
 assert (R/'research_r27/pipeline_complete.json').exists()
 for p in ['research_r24/pipeline_complete.json','research_r29/pipeline_complete.json','research_r30/pipeline_complete.json','noisy_adaptation_r19/pipeline_complete.json']:
  assert json.loads((R/p).read_text())['complete']
 for mode in ['wave','envelope']:
  for s in [25,50,100]:assert (R/'runs'/f'r33_joint_delta_{mode}{s}'/'evaluation.json').exists()
 frozen=json.loads((R/'research_r12/baseline_hashes.json').read_text());assert len(frozen)==164;assert all(hashlib.sha256((R/'runs/r11_joint_r11'/n).read_bytes()).hexdigest()==h for n,h in frozen.items())
 def load(tag):return {'candidate':tag,**json.loads((R/'runs'/tag/'evaluation.json').read_text())}
 baseline=load('r11_joint_r11');preferred=load('r17_blue_priority115');rows=[]
 for folder in (R/'runs').iterdir():
  if not folder.name.startswith(tuple(f'r{i}_' for i in range(17,34))) or not (folder/'evaluation.json').exists():continue
  d=load(folder.name);m=json.loads((folder/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'];assert d['files']==164 and d['all_io_checks_passed'] and d['excluded_files']==0 and not d['reference_gain_or_time_fitted'];rows.append(d)
 rows.sort(key=lambda d:d['mean_pesq_wb'],reverse=True);best=next(d for d in rows if d['mean_snr_db']>=baseline['mean_snr_db']);folder=R/'runs'/best['candidate'];hashes={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in frozen};assert set(p.name for p in folder.glob('*.wav'))==set(frozen)
 per_file=json.loads((folder/'per_file_scores.json').read_text());assert len(per_file)==164 and {v['file'] for v in per_file}==set(frozen);assert math.isclose(statistics.mean(v['pesq_wb'] for v in per_file),best['mean_pesq_wb'],abs_tol=1e-12);assert math.isclose(statistics.mean(v['snr_db'] for v in per_file),best['mean_snr_db'],abs_tol=1e-12)
 extra={}
 for key,file in [('fidelity','fidelity_scores.json'),('groups','r12_group_diagnostics.json'),('quality_proxy','quality_proxy_stride1.json')]:
  if (folder/file).exists():extra[key]=json.loads((folder/file).read_text())
 audit=json.loads((R/'noisy_adaptation_r19/parameter_provenance_audit.json').read_text());assert audit['passed'] and not audit['provided_clean_used'] and not audit['validation_audio_used_in_learning']
 result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'target_pesq_wb':3.8,'target_reached_on_complete_validation':best['mean_pesq_wb']>=3.8,'evaluation_files':164,'equal_weight_per_file':True,'frozen_baseline':baseline,'baseline_164_sha256_unchanged':True,'previous_user_preference':preferred,'best_experimental_candidate_preserving_baseline_mean_snr':best,'best_parent_manifest':json.loads((folder/'inference_complete.json').read_text()),'best_output_sha256':hashes,'best_additional_evaluations':extra,'completed_candidate_measurements':rows,'provided_clean_policy':'Provided Train and Validation Clean used only in isolated numeric scorers after complete outputs; not targets, losses, features, noise extraction, gain/delay fitting, listening or spectrogram sources','course_answer_code_used':False,'additional_training_input':'Existing Train Noisy with Noisy-derived pseudo targets only; not supplied Clean','training_provenance_audit_passed':True,'additional_training_auxiliary_holdout':json.loads((R/'noisy_adaptation_r19/heldout/comparison.json').read_text()),'auxiliary_holdout_is_not_main_validation_or_hidden_test':True,'new_speech_generated':False,'new_external_audio_corpus_downloaded':False,'public_pretrained_models_used':True,'all_tested_final_candidates_include_neural_enhancement':True,'github_modified_or_pushed_in_this_experiment':False,'github_last_verified_commit':'4c0f764c4064c3678f99fa3101d873ad90d1584b','submission_packaging_complete':False,'packaging_remaining':'Research drivers use local caches and Validation-specific manifests; portable new-input inference and final submission checks remain for later packaging','limits':['No hidden-test performance claim','Not every file improves; inspect per-file metrics and listening','PESQ and direct SNR do not establish perfect background-noise removal','Noisy-template matching improvements do not by themselves establish robustness to genuinely unseen noise','The newest highest-scoring output has not yet been preferred by the user in listening']}
 (R/'research_20261129_quality_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'completed_candidates':len(rows),'target_reached':result['target_reached_on_complete_validation'],'best':best,'top5':[{'candidate':d['candidate'],'pesq':d['mean_pesq_wb'],'snr':d['mean_snr_db']} for d in rows[:5]],'frozen_baseline_unchanged':True},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
