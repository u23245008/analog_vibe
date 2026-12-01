"""Read-only code/provenance audit. Does not open any supplied Clean waveform."""
import sys
from pathlib import Path
import ast,json,hashlib,re,statistics,datetime
R=Path(__file__).resolve().parent;V=R.parent;REPO=V/'analog_vibe'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def values(obj):
 if isinstance(obj,str):yield obj
 elif isinstance(obj,dict):
  for v in obj.values():yield from values(v)
 elif isinstance(obj,list):
  for v in obj:yield from values(v)
def lineage(root):
 seen={};pending=[root]
 while pending:
  tag=pending.pop()
  if tag in seen:continue
  p=R/'runs'/tag/'inference_complete.json'
  if not p.exists():continue
  m=json.loads(p.read_text());seen[tag]=m
  for s in values(m):
   if len(s)<160 and re.fullmatch(r'[A-Za-z0-9_.-]+',s) and s not in seen and (R/'runs'/s/'inference_complete.json').exists():pending.append(s)
 return seen
def main():
 source_matches=[];source_files=[p for p in sorted(R.glob('*.py')) if p.name!=Path(__file__).name]
 for p in source_files:
  tree=ast.parse(p.read_text(encoding='utf-8-sig'));hits=[{'line':n.lineno,'literal':n.value} for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in {'clean','clean_path','train/clean','validation/clean'}]
  if hits:source_matches.append({'file':p.name,'hits':hits,'classification':'Numerical post-output scorer' if p.name in ['evaluate.py','evaluate_fidelity.py','score_holdout_r19.py'] else 'Discards clean_path CSV metadata; no Clean audio read' if p.name=='prepare_r11.py' else 'Requires review'})
 legacy=[]
 for repo in sorted(V.glob('analog_vibe*')):
  cp=repo/'checkpoints/mask_cnn.pt'
  if cp.exists():legacy.append({'repository_copy':str(repo),'checkpoint':str(cp),'bytes':cp.stat().st_size,'sha256':sha(cp),'historical_clean_target_training_documented':(repo/'README_CNN_history.md').exists()})
 trainings=[]
 for folder in sorted(R.glob('noisy_*')):
  p=folder/'training_manifest.json'
  if not p.exists():continue
  m=json.loads(p.read_text());audit_path=folder/'parameter_provenance_audit.json';audit=json.loads(audit_path.read_text()) if audit_path.exists() else {};entry={'root':folder.name,'complete':m.get('complete',m.get('completed')),'provided_clean_used':m.get('provided_clean_used'),'validation_audio_used':m.get('validation_audio_used'),'reference_metric_labels_used':m.get('reference_metric_labels_used'),'initial_checkpoint_sha256':m.get('source_checkpoint_sha256'),'selected_checkpoint':m.get('selected_checkpoint'),'recorded_audit_passed':audit.get('passed')}
  if entry['selected_checkpoint']:
   cp=folder/'checkpoints'/entry['selected_checkpoint'];entry['actual_checkpoint_sha256']=sha(cp);entry['matches_recorded_checkpoint_hash']=audit.get('checkpoint_sha256')==entry['actual_checkpoint_sha256'] if audit.get('checkpoint_sha256') else None
  mismatches=[]
  for name,digest in audit.get('source_hashes',{}).items():
   if (R/name).exists() and sha(R/name)!=digest:mismatches.append(name)
  entry['source_files_changed_since_recorded_audit']=mismatches;trainings.append(entry)
 roots=['r11_joint_r11','r33_joint_delta_wave100','r38_resolution_fusion_a10_p50'];graphs={};bad=[];legacy_hashes={e['sha256'] for e in legacy}
 for root in roots:
  graph=lineage(root);entries=[]
  for tag,m in sorted(graph.items()):
   flags={k:m.get(k) for k in ['complete','provided_clean_used_in_inference','reference_gain_or_time_fitted','per_file_oracle_selection'] if k in m};legacy_reference=bool(legacy_hashes&set(values(m))) or any('mask_cnn.pt' in s or 'PairedSpeech' in s for s in values(m));entries.append({'candidate':tag,'flags':flags,'legacy_CNN_reference_found':legacy_reference})
   if m.get('provided_clean_used_in_inference') is True or m.get('reference_gain_or_time_fitted') is True or m.get('per_file_oracle_selection') is True or legacy_reference:bad.append({'root':root,'candidate':tag,'flags':flags,'legacy_CNN_reference_found':legacy_reference})
  ev=json.loads((R/'runs'/root/'evaluation.json').read_text());per=json.loads((R/'runs'/root/'per_file_scores.json').read_text());assert len(per)==ev['files']==164 and ev['excluded_files']==0;assert abs(statistics.mean(x['pesq_wb'] for x in per)-ev['mean_pesq_wb'])<1e-12
  graphs[root]={'declared_ancestor_nodes':len(graph),'entries':entries,'score':ev,'finite_snr_range_db':[min(x['snr_db'] for x in per),max(x['snr_db'] for x in per)],'scope':'Declared run parents plus recognizable cached-run strings; implicit Train-Noisy bank and teacher sources reviewed separately in code'}
 run_flags=[];run_count=0
 for p in (R/'runs').glob('*/inference_complete.json'):
  m=json.loads(p.read_text());run_count+=1
  for k in ['provided_clean_used_in_inference','per_file_oracle_selection','reference_gain_or_time_fitted']:
   if m.get(k) is True:run_flags.append({'candidate':p.parent.name,'flag':k})
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);cache=R/'noisy_only_cache/train_gap_native_r34';source_audit=[]
 if (cache/'sources.json').exists():
  for name,entry in json.loads((cache/'sources.json').read_text()).items():
   source_audit.append({'file':name,'input_matches_current_Train_Noisy':sha(data/'train/noisy'/name)==entry['source_noisy_sha256'],'cached_voice_hash_matches':sha(cache/'voices'/name)==entry['voice_sha256']})
 frozen=json.loads((R/'research_r34/frozen_37540.json').read_text());frozen_ok=all(sha(R/'runs/r33_joint_delta_wave100'/n)==h for n,h in frozen['hashes'].items());reset=json.loads((R/'reset_record.json').read_text(encoding='utf-8-sig'));legacy_removed=not Path(reset['deleted_path']).exists()
 result={'audit_time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Existing source code, hashes, run lineage, training records and saved numeric scores; no new enhancement/training/scoring run','provided_clean_waveforms_opened_by_this_audit':False,'current_own_python_files_scanned':len(source_files),'direct_clean_path_literal_scan':source_matches,'training_record_checks':trainings,'declared_lineage_checks':graphs,'lineage_red_flags':bad,'all_existing_run_manifests_scanned':run_count,'run_manifest_red_flags':run_flags,'fresh_reference_cache_source_hash_checks':source_audit,'frozen_37540_outputs_unchanged':frozen_ok,'reset_record':reset,'reset_directory_currently_absent':legacy_removed,'legacy_supervised_CNN_copies_still_present':legacy,'confirmed_historical_clean_use':'Repository legacy PairedSpeech reads Noisy/Clean pairs and experiment.py train_epoch uses Clean spectrum as target. CNN README documents provided CNN architecture and distributed-weight baseline evaluation. These are historical, not part of current declared lineage.','policy_distinction':'Course permits Train-Clean supervised training and provided example notebook/pretrained models. User later imposed stricter provided-Clean-for-scoring-only and no-answer-code requirements. Historical supervised CNN does not satisfy current user restriction if reused.','current_clean_reads_reviewed':['Validation Clean: isolated evaluate.py PESQ/SNR after complete output set','Validation Clean: isolated evaluate_fidelity.py numeric STOI/activity/level metrics after complete output set; no masks reused for enhancement','Train Clean: score_holdout_r19.py numeric comparison only after both 48-file benchmark output sets complete'],'model_selection':'Saved Validation numeric scores used to choose global algorithms/parameters; not blind held-out testing, and not a demonstration of hidden-test generalization','submission_blockers':['Current high-score research drivers/cache reconstruction do not constitute arbitrary-input 483-file offline inference','Hard-coded validation count, cache-key filenames and local absolute paths must be replaced in final runner','Package actual selected weights, settings and any Noisy-derived reference bank needed at inference','Exclude or clearly retire the tracked historical Clean-trained CNN and old entry points from a submission following the current user condition','Verify fresh checkout/offline inference, strict one-to-one WAV I/O, actual LFS objects','Finalize actual-version results, external source/version/data disclosures, AI usage form and report at submission time'],'limits':['No complete historical OS file-access trace exists; metadata claims alone cannot prove every past action','Deleted legacy experiment contents cannot now be re-inspected','Static direct-path/declared-parent scan is not a formal proof against every conceivable dynamic read or undeclared dependency','Original course answer/notebook code was not opened for comparison in this audit; historical README demonstrates example-CNN use but cannot establish that no course code was ever viewed','Externally pretrained weights may have been trained with external clean speech; complete external pretraining overlap is not established']}
 (R/'data_use_audit_20261130.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'source_files':len(source_files),'direct_clean_read_locations':source_matches,'trainings':trainings,'lineage_sizes':{k:v['declared_ancestor_nodes'] for k,v in graphs.items()},'lineage_red_flags':bad,'all_run_manifest_count':run_count,'run_manifest_red_flags':run_flags,'fresh_cache_files':len(source_audit),'fresh_cache_all_hashes_match':all(v['input_matches_current_Train_Noisy'] and v['cached_voice_hash_matches'] for v in source_audit),'legacy_cnn_copies':len(legacy),'deleted_old_dir_absent':legacy_removed,'frozen_37540_unchanged':frozen_ok},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
