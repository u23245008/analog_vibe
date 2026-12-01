"""Audit/pack completed experiments. Never opens supplied Clean waveforms."""
import sys
from pathlib import Path
import json,math,hashlib,zipfile,shutil,ast
R=Path(__file__).resolve().parent
BASE='r4_review_context_delta_envelope100'
GENTLE='r5_post_tilt_25_-300'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,j):p.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf-8')
def selected(n):return n.startswith('r5_') or (n.startswith(('dnf_','vad_')) and n.endswith('_'+BASE))
def evals(n):return read(R/'runs'/n/'evaluation.json')
def main():
 baseline=evals(BASE);bp={x['file']:x for x in read(R/'runs'/BASE/'per_file_scores.json')}
 feedback=read(R/'listening_feedback_round_e.json') if (R/'listening_feedback_round_e.json').exists() else None
 preferred=feedback['preferred_candidate'] if feedback else BASE
 folders=sorted(p for p in (R/'runs').iterdir() if p.is_dir() and selected(p.name))
 assert all((p/'evaluation.json').exists() and (p/'inference_complete.json').exists() for p in folders)
 # Correct descriptive provenance only. WAV samples and scores are unchanged.
 for p in folders:
  m=read(p/'inference_complete.json')
  if p.name.startswith('r5_post_'):
   m.pop('tilt_broad_shelves_db',None);r=m['recipe'];m['broad_shelves_db']={'low':r[1],'high':r[2]} if r[0]=='tilt' else None
  if p.name.startswith(('r5_melproject_','r5_lowpower_')):m['Noisy_derived_baseline_rms_preserved']=True
  if p.name=='r5_usef_self_fullband':m['cue_mode']='self';m['reference_selection']='Same clip eligible Noisy-derived TF-Locoformer estimate, not true reference audio'
  if p.name=='r5_usef_fullband':m['cue_mode']='profile'
  if p.name.startswith('r5_metricgan_'):m['whole_SpeechBrain_pipeline_parity_test_available']=False;m['parity_scope']='Generator architecture compared to official class using a thin full-length torch LSTM bridge, not the entire SpeechBrain package'
  write(p/'inference_complete.json',m)
 rows=[]
 for p in folders:
  j=read(p/'evaluation.json');m=read(p/'inference_complete.json');per=read(p/'per_file_scores.json')
  assert j['files']==164 and j['excluded_files']==0 and j['all_io_checks_passed'] and not j['reference_gain_or_time_fitted']
  assert m['complete'] and m['provided_clean_used_in_inference'] is False and len(per)==164
  assert {x['file'] for x in per}==set(bp)==set(m['input_files'])
  for key,mean in [('pesq_wb','mean_pesq_wb'),('snr_db','mean_snr_db')]:assert math.isclose(sum(x[key] for x in per)/164,j[mean],abs_tol=1e-10)
  dp=[x['pesq_wb']-bp[x['file']]['pesq_wb'] for x in per];ds=[x['snr_db']-bp[x['file']]['snr_db'] for x in per]
  row={'candidate':p.name,**j,'delta_pesq_vs_baseline':j['mean_pesq_wb']-baseline['mean_pesq_wb'],'delta_snr_vs_baseline':j['mean_snr_db']-baseline['mean_snr_db'],'files_pesq_improved':sum(v>0 for v in dp),'files_snr_improved':sum(v>0 for v in ds),'worst_file_delta_pesq':min(dp),'worst_file_delta_snr_db':min(ds)}
  for f,k in [('fidelity_scores.json','fidelity'),('quality_proxy_stride1.json','quality_proxy')]:
   if (p/f).exists():row[k]=read(p/f).get('summary',read(p/f))
  rows.append(row)
 rows.sort(key=lambda x:x['mean_pesq_wb'],reverse=True)
 best=next(x for x in rows if x['mean_snr_db']>=baseline['mean_snr_db']);name=best['candidate']
 assert name=='r5_final_merge_envelope100',name
 for n in [BASE,GENTLE,name]:
  assert read(R/'runs'/n/'fidelity_scores.json')['summary']['files']==164
  assert read(R/'runs'/n/'quality_proxy_stride1.json')['summary']['files']==164
 plan=read(R/'round_20261128e.json')
 plan.update({'status':'completed_current_experiments_targets_not_reached','fully_scored_candidates':len(rows),'files_per_candidate':164,'baseline':BASE,'baseline_metrics':baseline,'first_target':3.6,'ultimate_target':3.7,'first_target_achieved':best['mean_pesq_wb']>=3.6,'ultimate_target_achieved':best['mean_pesq_wb']>=3.7,'best_numeric_with_baseline_snr':name,'best_metrics':evals(name),'highest_pesq_without_snr_constraint':rows[0],'working_baseline_unchanged':True,'new_candidate_listening_confirmed':False,'listening_question_candidate':GENTLE,'listening_feedback_this_round':'No reply received during experiments; not inferred from elapsed time','provided_clean_use':'Numerical scoring only after complete outputs, in isolated scorers. No training/inference/gain or delay fitting/listening/spectrogram use.','provided_answer_code_opened':False,'github_modified':False,'completed_results_so_far':rows,'pending_model':None,'limitations':['No 3.6 or 3.7 claim: full Validation mean did not reach either.','Human listening has not confirmed the new numeric candidate.','Some individual files regress despite improved means.','DNSMOS is only an external model estimate.','Repeated Validation tuning does not establish hidden-set generalization.','Filename-neighbor context and reference pooling are research assumptions. General arbitrary-file inference is not packaged here.']})
 if feedback:plan.update({'human_preferred_candidate':preferred,'human_preferred_metrics':evals(preferred),'working_baseline_unchanged':False,'listening_feedback_this_round':feedback,'listening_reply_received':True})
 write(R/'round_20261128e.json',plan)
 status=read(R/'current_status.json');status.update({'status':'Completed current experiments; 3.6 and 3.7 not reached','working_baseline':BASE,'baseline_mean_pesq_wb':baseline['mean_pesq_wb'],'baseline_mean_snr_db':baseline['mean_snr_db'],'new_numeric_review_candidate':name,'review_mean_pesq_wb':best['mean_pesq_wb'],'review_mean_snr_db':best['mean_snr_db'],'review_stoi':best['fidelity']['mean_stoi'],'new_outputs_fully_scored':len(rows),'first_target_achieved':plan['first_target_achieved'],'target_achieved':plan['ultimate_target_achieved'],'listening_feedback_round_e':'Pending, baseline preserved','details':'round_20261128e.json'})
 if feedback:
  pm=evals(preferred);pf=read(R/'runs'/preferred/'fidelity_scores.json')['summary']
  status.update({'working_baseline':preferred,'baseline_mean_pesq_wb':pm['mean_pesq_wb'],'baseline_mean_snr_db':pm['mean_snr_db'],'baseline_stoi':pf['mean_stoi'],'experiment_start_baseline':BASE,'human_listening_feedback':feedback['user_feedback'],'listening_feedback_round_e':'3.5346 preferred on two difficult clips; new 3.5553 not yet heard'})
 write(R/'current_status.json',status)
 out=R/'deliverables_20261128e';out.mkdir(exist_ok=True)
 lines=['2차 챌린지 추가 실험 — 2026-11-28','',f"기준: {BASE}: PESQ-WB {baseline['mean_pesq_wb']:.10f}, 평균 SNR {baseline['mean_snr_db']:.10f} dB",f"이번 완료 후보 설정: {len(rows)}개. 각 Validation 164개 전체, 제외 0. 파일별 PESQ-WB 16 kHz 및 SNR의 산술평균.",f"기준 평균 SNR 이상인 최고 수치 후보: {name}",f"PESQ-WB {best['mean_pesq_wb']:.10f} / SNR {best['mean_snr_db']:.10f} dB",'3.6 및 3.7 목표 미달성. 기존 기준 버전은 교체하지 않음. 새 후보의 청취 선호는 아직 확인되지 않음.','','최고 후보 구성:','1. 3.5172 기준에 저역 +0.5 dB, 고역 최대 -6 dB의 넓고 완만한 셸프를 적용하고 기준 RMS를 보존. 주파수 대역을 0으로 잘라내지는 않지만 고음/자음의 음색 변화 가능성은 있음.','2. TF-Locoformer 원형·부호 반전·인접 Noisy 문맥·공통 잡음 전처리·가역적 프리엠퍼시스의 5개 추론 결과를 평균. 이 결과의 위상 정보를 크기 스펙트럼과 분리하여 50% 결합.','3. 공통 잡음 전처리 전후 TF-Locoformer의 스펙트럼 변화량을 ±1 dB로 제한해 전달. 기준 음성 RMS를 보존.','모든 파라미터와 선택 규칙은 고정하거나 Noisy/Noisy 기반 출력에서 계산했다. 파일별 실제 PESQ·SNR을 보고 처리 방식을 고르는 oracle 선택은 사용하지 않았다.','','다른 비교:','정상/가역 전처리 및 분리된 크기·위상 결합, 중앙값 기반 약한 피크 억제, 잔여 성분 상관 제거, 배음/음성 추정 기반 억제, 멜 전력 매칭, 다중 프레임 Wiener, 신경망 VAD 보호, 스펙트럼 동적 범위 확장, 완만한 셸프를 비교.','외부 공개 SEMamba++, CleanMel 재추론, MetricGAN+ 및 제한적 마스크 변형, CMGAN 원형/재추론, 화자 조건부 G-MaP-SE, USEF-TFGridNet 화자 참조/자기 참조를 비교.','SEMamba++는 CUDA Mamba를 수식 동등의 이식 백엔드로 대체했고, 기본 scan의 직렬 대비 수치 오차는 확인했으나 전체 공식 CUDA 실행과의 동등성은 확인하지 못했다. 이 결과를 공식 모델의 벤치마크 성능이라고 해석하지 않는다.','MetricGAN+는 공개 구조와 가중치를 엄격하게 로드하고 얇은 전체 길이 LSTM 브리지를 사용하는 공식 클래스와 출력을 비교했다. 전체 SpeechBrain 설치에 대한 end-to-end 동등성 검증은 수행하지 않았다.','G-MaP-SE에서 사용한 clean_gmm_mu_k.pt는 외부 공개 모델에 포함된 학습 통계이며 과제의 Clean 음성 파일이 아니다. 과제 Clean으로 해당 통계를 학습·수정하지 않았다.','USEF는 8 kHz 모델의 낮은 대역과 기준 16 kHz 출력의 높은 대역을 결합해 출력 대역을 보존했다. 참조는 Noisy 기반 모델 출력에서만 골랐으며 실제 Clean을 등록 음성으로 사용하지 않았다. 참조 변경에도 현재 후보보다 낮아 채택하지 않았다.','인접 Noisy 구간의 중복 음성 가능성도 확인했지만 0.5초 이상 구간에서 상관도 0.8을 넘는 강한 중복 쌍이 없어 중복 평균화는 적용하지 않았다.','','품질 진단:']
 for n in [BASE,GENTLE,name,'r5_compound_expand_file5']:
  j=evals(n);f=read(R/'runs'/n/'fidelity_scores.json')['summary'];q=read(R/'runs'/n/'quality_proxy_stride1.json')['summary']
  lines.append(f"{n}: PESQ {j['mean_pesq_wb']:.8f}; SNR {j['mean_snr_db']:.8f} dB; STOI {f['mean_stoi']:.8f}; 활동 음성 평균 레벨차 {f['mean_active_level_difference_db']:.8f} dB; 비활동 구간 출력 레벨 {f['mean_inactive_output_level_dbfs']:.8f} dBFS; DNSMOS 추정 SIG {q['mean_SIG']:.8f}, BAK {q['mean_BAK']:.8f}, OVRL {q['mean_OVRL']:.8f}")
 lines += ['평균 SNR/STOI 및 음성 크기 지표는 유지·개선됐지만, DNSMOS SIG 추정은 소폭 낮아졌고 BAK 추정은 높아졌다. 청취를 통해 음색과 자음 보존을 확인해야 한다. DNSMOS는 실제 청취 MOS가 아니다.',f"최고 후보의 기준 대비 PESQ 개선 파일: {best['files_pesq_improved']}/164; SNR 개선 파일: {best['files_snr_improved']}/164; 가장 큰 파일별 PESQ 하락 {best['worst_file_delta_pesq']:+.8f}; 가장 큰 파일별 SNR 하락 {best['worst_file_delta_snr_db']:+.8f} dB.",'평균 개선은 모든 파일의 잡음 제거·음질 개선을 뜻하지 않는다. 완전한 잡음 제거, 음성 무손상, 히든 테스트의 동일 점수는 확인되지 않았다.','약한 보정 3.5346에 대한 두 어려운 구간의 A/B를 제시했으나 이번 실험 중 답변이 도착하지 않아 음질 선호를 추정하지 않았다. 최고 3.5553의 별도 비교 파일도 최저 점수/최대 하락 구간을 기준으로 준비했다.','','데이터/작업 규칙:','제공 Clean은 모든 출력 저장이 끝난 후 독립 수치 채점에만 사용했다. 학습·추론·증류 타깃·정답 기반 음량/지연 보정·청취·스펙트로그램 확인에는 사용하지 않았다. 과제와 함께 제공된 답안 구현은 열지 않았으며 외부 공개 연구 구현은 참고했다. GitHub 저장소는 수정하지 않았다.','ZIP은 연구용 Validation 결과 WAV 모음이며 설치 가능한 최종 제출 패키지가 아니다. 연구 실행기는 알려진 164개·16 kHz·3초 자료와 일부 파일명 문맥/화자 규칙을 전제로 한다. 임의 파일명/채널/길이의 제출 실행기는 별도 일반화·검증이 필요하다.','','공식 출처:','https://github.com/merlresearch/tf-locoformer','https://github.com/Eddieyjlee/SEMambapp','https://github.com/Audio-WestlakeU/CleanMel','https://huggingface.co/speechbrain/metricgan-plus-voicebank','https://github.com/ruizhecao96/CMGAN','https://github.com/Hello3orld/G-MaP-SE','https://github.com/ZBang/USEF-TSE','https://huggingface.co/ZBang/USEF-TSE','https://huggingface.co/Wespeaker/wespeaker-voxceleb-ecapa-tdnn512','https://www.eurasip.org/Proceedings/Eusipco/eusipco2019/Proceedings/papers/1570529386.pdf','https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS','','전체 설정별 점수: 이름 | 평균 PESQ-WB | 평균 SNR dB | 기준 대비 PESQ | 기준 대비 SNR']
 lines += [f"{r['candidate']} | {r['mean_pesq_wb']:.8f} | {r['mean_snr_db']:.8f} | {r['delta_pesq_vs_baseline']:+.8f} | {r['delta_snr_vs_baseline']:+.8f}" for r in rows]
 if feedback:
  lines=[line.replace('기존 기준 버전은 교체하지 않음. 새 후보의 청취 선호는 아직 확인되지 않음.','3.5172 출력은 보존. 사용자가 두 어려운 구간에서 선호한 3.5346을 청취 기준으로 기록. 최고 수치 3.5553은 청취 확인 전.') if '기존 기준 버전은 교체하지 않음.' in line else line for line in lines]
  lines=[('사용자는 A(3.5172)보다 B(3.5346)가 더 좋다고 답했다. 이는 두 구간의 청취 선호이며 모든 파일의 확인을 뜻하지 않는다. 최고 수치 3.5553은 선호 기준 3.5346과 비교할 수 있도록 최저 점수/최대 하락 구간을 준비했지만 아직 청취 확인 전이다.' if '약한 보정 3.5346에 대한 두 어려운' in line else line) for line in lines]
 report=R/'experiment_report_20261128e.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
 scripts=sorted(set(list(R.glob('*_r5.py'))+list(R.glob('r5_*.py'))+[R/n for n in ['infer_cleanmel.py','infer_loco_r4.py','project_cleanmel_r2.py','refine_magnitude.py','r3_context_delta.py','r4_decoupled_fusion.py','new_model_fusion.py','ensemble_recipe.py','contrast_candidates.py','dnf_candidates.py','residual_candidates.py','evaluate.py','evaluate_fidelity.py','score_round.py','quality_proxy.py']]))
 hashes={}
 for p in scripts:
  ast.parse(p.read_text(encoding='utf-8-sig'),filename=p.name);hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 write(out/'research_source_hashes.json',hashes)
 lineage={}
 def visit(n):
  if n in lineage:return
  p=R/'runs'/n/'inference_complete.json'
  if not p.exists():return
  m=read(p);assert m['complete'] and m['provided_clean_used_in_inference'] is False;lineage[n]=m
  parents=m.get('parents',[])+([m['parent']] if isinstance(m.get('parent'),str) else [])
  if isinstance(m.get('recipe'),dict):parents+=m['recipe'].get('parents',[])
  for k in ['base','expert']:
   if isinstance(m.get(k),str):parents.append(m[k])
  for pn in parents:
   if isinstance(pn,str) and Path(pn).name==pn:visit(pn)
 for n in [BASE,GENTLE,name,'r2_safe_balanced50']:visit(n)
 write(out/'Noisy_only_lineage.json',lineage)
 for f in ['experiment_report_20261128e.txt','round_20261128e.json','current_status.json','listening_preference.json','listening_feedback_round_e.json']:
  if (R/f).exists():shutil.copy2(R/f,out/f)
 for candidate,label in [(GENTLE,'gentle'),(name,'numeric_review')]:
  folder=R/'runs'/candidate;marker=read(folder/'inference_complete.json');names=sorted(marker['input_files'])
  manifest={'candidate':candidate,'role':label,'files':164,'metrics':evals(candidate),'provided_clean_included':False,'not_installable_submission_package':True,'human_listening_confirmed':False,'sha256':{n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in names}}
  write(out/f'{label}_manifest.json',manifest)
  if feedback and candidate==preferred:
   manifest.update({'human_listening_confirmed':True,'human_listening_scope':'Two difficult comparison clips; not every-file approval'});write(out/f'{label}_manifest.json',manifest)
  dest=out/f"{label}_{evals(candidate)['mean_pesq_wb']:.4f}_outputs.zip"
  with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
   for n in names:z.write(folder/n,'output/'+n)
   for f in ['evaluation.json','per_file_scores.json','inference_complete.json','fidelity_scores.json','quality_proxy_stride1.json']:z.write(folder/f,'metrics/'+f)
   for f in [report,out/f'{label}_manifest.json',out/'Noisy_only_lineage.json',out/'research_source_hashes.json']:z.write(f,f.name)
   listening=R/('listening_20261128e' if label=='gentle' else 'listening_20261128e_best')
   for f in listening.iterdir():
    if f.is_file():z.write(f,'comparison/'+f.name)
  with zipfile.ZipFile(dest) as z:assert z.testzip() is None and len([n for n in z.namelist() if n.startswith('output/') and n.endswith('.wav')])==164
 print(json.dumps({'settings':len(rows),'best':name,'pesq':best['mean_pesq_wb'],'snr':best['mean_snr_db'],'source_files_syntax_checked':len(hashes),'lineage_nodes':len(lineage),'out':str(out)},ensure_ascii=False))
if __name__=='__main__':main()
