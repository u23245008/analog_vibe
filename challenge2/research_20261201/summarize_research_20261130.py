"""Summarize completed saved metrics and provenance; never reads provided audio."""
import sys
from pathlib import Path
import json,re,hashlib,datetime,subprocess
R=Path(__file__).resolve().parent
def main():
 rows=[]
 for p in (R/'runs').glob('*/evaluation.json'):
  match=re.match(r'r(\d+)_',p.parent.name)
  if not match or not 34<=int(match[1])<=59:continue
  ev=json.loads(p.read_text());meta=json.loads((p.parent/'inference_complete.json').read_text());assert ev['files']==164 and ev['all_io_checks_passed'] and ev['excluded_files']==0 and meta['complete'] and not meta['provided_clean_used_in_inference'];rows.append({'candidate':p.parent.name,'round':int(match[1]),'mean_pesq_wb':ev['mean_pesq_wb'],'mean_snr_db':ev['mean_snr_db'],'files':164})
 rows.sort(key=lambda d:d['mean_pesq_wb'],reverse=True);assert rows
 best=rows[0];by_method={str(i):next(d for d in rows if d['round']==i) for i in sorted({d['round'] for d in rows})};models=['r17_blue_priority115','r38_resolution_fusion_a10_p50','r40_loco_delta_envelope50','r52_consensus_f50','r50_quality_guard_w20','r55_tonal_f50','r58_joint_wave_a50_p100','r59_conservative_25','r59_conservative_50','r59_conservative_75'];details={}
 for name in models:
  folder=R/'runs'/name;item={'evaluation':json.loads((folder/'evaluation.json').read_text())}
  for extra in ['cohort_audit_r41.json','quality_proxy_stride1.json','fidelity_scores.json']:
   if (folder/extra).exists():
    v=json.loads((folder/extra).read_text());item[extra]=v.get('summary',{k:w for k,w in v.items() if k not in ['per_file','cohorts']})
  details[name]=item
 stages={'r47':'noisy_adaptation_r47/pipeline_complete.json','r48':'research_r48/pipeline_complete.json','r49':'research_r49/pipeline_complete.json','r50':'research_r50/pipeline_complete.json','r51':'research_r51/pipeline_complete.json','r53':'research_r53/pipeline_complete.json','r56':'research_r56/pipeline_complete.json','r57':'research_r57/pipeline_complete.json','r58':'research_r58/pipeline_complete.json','r59':'research_r59/pipeline_complete.json'};completed={k:(R/p).exists() for k,p in stages.items()};folder=R/'runs'/best['candidate'];names=json.loads((folder/'inference_complete.json').read_text())['input_files'];hashes={n:hashlib.file_digest((folder/n).open('rb'),'sha256').hexdigest() for n in names};assert len(hashes)==164
 audit=json.loads((R/'noisy_adaptation_r47/parameter_provenance_audit.json').read_text());assert audit['passed'] and not audit['provided_clean_used'];heldout=json.loads((R/'noisy_adaptation_r47/heldout/comparison.json').read_text())
 summary={'date_kst':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),'all_launched_pipelines_complete':all(completed.values()),'pipeline_status':completed,'validation_files_each':164,'mean_weighting':'Equal weight per file, PESQ-WB at 16 kHz; direct SNR; no reference-based gain/delay fitting or exclusions','completed_scored_candidates_this_range':len(rows),'highest_numeric_candidate':best,'target_3_8_achieved':best['mean_pesq_wb']>=3.8,'target_3_9_achieved':best['mean_pesq_wb']>=3.9,'best_by_method':by_method,'completed_results':rows,'quality_details':details,'best_output_sha256':hashes,'additional_learning_audit':audit,'additional_learning_48_file_comparison':heldout,'provided_clean_use':'Only isolated numerical scorers, after complete inference; no provided Clean in training, pseudo-targets, feature construction or inference','provided_answer_code_inspected':False,'new_speech_synthesis_used':False,'github_modified_in_this_round':False,'human_preference_new_3_76_candidates':'User prefers r40_loco_delta_envelope50 (3.7602513) over 3.7175 on three listening cases; later candidates pending listening','limits':['Some validation files still regress; do not claim every file improved.','Raw 48-file model-only comparison does not establish full-pipeline hidden-test generalization.','Many configurations have been compared on this validation set; validation maximum is not a hidden-test prediction.','No objective score proves perfect preservation or complete noise removal.']};(R/'research_round_20261130_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:summary[k] for k in ['all_launched_pipelines_complete','pipeline_status','completed_scored_candidates_this_range','highest_numeric_candidate','target_3_8_achieved','target_3_9_achieved']}),flush=True)
if __name__=='__main__':main()
