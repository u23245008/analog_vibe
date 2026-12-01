"""Audit completed, scored experiments and archive outputs; no reference audio reads."""
import sys
from pathlib import Path
import json,math,hashlib,zipfile,shutil
R=Path(__file__).resolve().parent
START='r3_context3000_delta_wave25'
PREFERRED='pcs_10_r4_loco_decoupled_a25_p50'
REVIEW='r4_review_context_delta_envelope100'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def metrics(name):return read(R/'runs'/name/'evaluation.json')
def selected(n):return n.startswith(('r4_','new_r4_')) or (n.startswith('pcs_') and '_r4_' in n)
def main():
 start=metrics(START);pref=metrics(PREFERRED)
 reference={x['file']:x for x in read(R/'runs'/PREFERRED/'per_file_scores.json')}
 rows=[];unscored=[]
 for folder in sorted((R/'runs').iterdir()):
  if not folder.is_dir() or not selected(folder.name):continue
  if not (folder/'evaluation.json').exists():
   unscored.append(folder.name);continue
  j=read(folder/'evaluation.json');m=read(folder/'inference_complete.json');per=read(folder/'per_file_scores.json')
  assert j['files']==164 and j['excluded_files']==0 and j['all_io_checks_passed'] and not j['reference_gain_or_time_fitted']
  assert m['complete'] and m['provided_clean_used_in_inference'] is False
  assert len(per)==164 and {x['file'] for x in per}==set(reference)==set(m['input_files'])
  for key,mean in [('pesq_wb','mean_pesq_wb'),('snr_db','mean_snr_db')]:
   assert math.isclose(sum(x[key] for x in per)/164,j[mean],abs_tol=1e-10)
  delta=[x['pesq_wb']-reference[x['file']]['pesq_wb'] for x in per]
  row={'candidate':folder.name,**j,'delta_pesq_vs_preferred':j['mean_pesq_wb']-pref['mean_pesq_wb'],'delta_snr_vs_preferred':j['mean_snr_db']-pref['mean_snr_db'],'files_pesq_improved_vs_preferred':sum(x>0 for x in delta),'worst_file_delta_pesq_vs_preferred':min(delta),'identity_reconstruction_control':folder.name=='r4_cunet_full_a0_p0'}
  for f,k in [('fidelity_scores.json','fidelity'),('quality_proxy_stride1.json','quality_proxy')]:
   if (folder/f).exists():row[k]=read(folder/f).get('summary',read(folder/f))
  rows.append(row)
 assert unscored==['r4_loco_ctx500_uncropped'],unscored
 rows.sort(key=lambda x:x['mean_pesq_wb'],reverse=True)
 eligible=[r for r in rows if r['mean_snr_db']>=pref['mean_snr_db'] and not r['identity_reconstruction_control']]
 best=eligible[0];assert best['candidate']==REVIEW
 plan=read(R/'round_20261128d.json')
 plan.update({'status':'completed_experiments_primary_3.5_achieved_3.6_unmet','fully_scored_candidates':len(rows),'files_per_candidate':164,'first_target_pesq_achieved':True,'ultimate_target_achieved':best['mean_pesq_wb']>=3.6,'human_preferred_candidate':PREFERRED,'human_preferred_metrics':pref,'latest_numeric_candidate':REVIEW,'latest_numeric_pesq_wb':best['mean_pesq_wb'],'latest_numeric_snr_db':best['mean_snr_db'],'best_numeric_with_preferred_snr':REVIEW,'raw_table_numeric_max':rows[0]['candidate'],'raw_table_numeric_max_note':'Zero expert-weight STFT/PCM reconstruction control; tiny score difference is not an expert-model improvement.','completed_results_so_far':rows,'unscored_intermediates':{'r4_loco_ctx500_uncropped':'Four-second context intermediate; cropped three-second output r4_loco_ctx500 is scored.'},'quality_scope':'User prefers 3.5078 on two difficult clips. New 3.5172 remains pending listening, with full numerical voice/quality diagnostics.','noisy_only_methods':['TF-Locoformer DNS; sign-flip test-time ensemble','Decoupled magnitude/phase mixtures; PCS and spectral envelope correction','TFGridNet URGENT25, TUSS, RE-USE, CleanUNet official pretrained comparisons','Harmonic protection, cross-fitted multi-reference Noisy cancellation, speech-presence gates','Frozen SQUIM Noisy-only routing (rejected)','Filename-neighbor Noisy context; bounded context-induced spectral correction'],'provided_answer_code_opened':False,'github_modified':False})
 (R/'round_20261128d.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
 status=read(R/'current_status.json')
 status.update({'status':'Completed current experiments: 3.5 achieved; 3.6 not achieved','working_baseline':PREFERRED,'new_numeric_review_candidate':REVIEW,'review_mean_pesq_wb':best['mean_pesq_wb'],'review_mean_snr_db':best['mean_snr_db'],'review_stoi':best['fidelity']['mean_stoi'],'new_outputs_fully_scored':len(rows),'first_target_achieved':True,'target_achieved':best['mean_pesq_wb']>=3.6,'details':'round_20261128d.json'})
 (R/'current_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
 out=R/'deliverables_20261128d';out.mkdir(exist_ok=True)
 lines=['2차 챌린지 추가 실험 — 2026-11-28','',f'완료: {len(rows)}개 후보, 각 Validation 164개 전체, 파일 제외 0. PESQ-WB 16 kHz, 파일별 점수의 산술평균.',f"시작 기준: {start['mean_pesq_wb']:.8f} / SNR {start['mean_snr_db']:.8f} dB",f"사용자 청취 선호 기준: {pref['mean_pesq_wb']:.8f} / SNR {pref['mean_snr_db']:.8f} dB ({PREFERRED})",f"새 수치 검토 후보: {best['mean_pesq_wb']:.8f} / SNR {best['mean_snr_db']:.8f} dB ({REVIEW})",'1차 목표 3.5 달성. 3.6 미달성. 히든 테스트 성능 미확인.','','방법: 공개 TF-Locoformer DNS의 크기 및 위상 정보를 기존 Noisy 기반 처리에 서로 다른 비율로 결합. 부호 반전 추론 평균, PCS, 0.5초씩 확장한 Noisy 문맥의 변화량을 ±1 dB로 제한한 스펙트럼 보정을 비교했다.','다른 공개 모델(TFGridNet URGENT25, TUSS, RE-USE, CleanUNet), 음성 존재 게이트, 배음 보호, Noisy 다중 참조 상쇄, 무참조 품질 추정 선택도 시험했으나 최종 기준보다 좋은 조건을 달성하지 못했다.','제공 Clean은 모든 출력 저장 완료 후 독립 수치 평가에만 사용했다. 학습/추론/보정/청취 입력에는 사용하지 않았고 제공 답안 코드도 열지 않았다. 외부 공개 모델은 사용했다. GitHub는 수정하지 않았다.','','품질 해석: 사용자는 3.5078을 이전 3.4409보다 선호했다(어려운 두 구간). 새 3.5172는 아직 사용자 청취 검증 전이며 기준 버전을 대체하지 않는다.']
 for name in [PREFERRED,REVIEW]:
  folder=R/'runs'/name;f=read(folder/'fidelity_scores.json')['summary'];q=read(folder/'quality_proxy_stride1.json')['summary']
  lines += [f"{name}: STOI {f['mean_stoi']:.8f}; 활동 음성 평균 레벨차 {f['mean_active_level_difference_db']:.8f} dB; DNSMOS 추정 SIG {q['mean_SIG']:.8f}, BAK {q['mean_BAK']:.8f}, OVRL {q['mean_OVRL']:.8f}"]
 lines += ['DNSMOS는 모델 추정치이며 청취 MOS가 아니다. 작은 지표 차이가 체감 개선을 보장하지 않는다. 모든 파일의 잡음 제거 개선/목소리 무손상/완전한 잡음 제거가 확인된 것은 아니다.',f"새 후보의 파일별 PESQ 개선 수: {best['files_pesq_improved_vs_preferred']}/164; 최악 파일 PESQ 변화 {best['worst_file_delta_pesq_vs_preferred']:+.8f}.",'인접 구간 번호가 실제 연속 음성이라는 보장은 없다. 문맥 경로는 알려진 파일명/16 kHz/3초 자료를 위한 연구용이며 임의 파일명·길이·채널의 일반 제출 실행기는 별도 구현/검증이 필요하다.','Validation을 반복 비교하여 선택했으므로 히든 테스트 일반화는 미확인. 출력 ZIP은 연구용 결과 WAV 모음이며 설치 가능한 제출 패키지가 아니다.','r4_cunet_full_a0_p0의 3.51731838은 외부 모델 가중치 0인 재구성 대조군이다. STFT/PCM 재저장에 따른 약 0.0001 차이를 외부 모델의 개선으로 해석하지 않는다.','','공식 자료:','https://github.com/merlresearch/tf-locoformer','https://www.merl.com/research/downloads/TF-Locoformer','https://huggingface.co/kohei0209/tfgridnet_urgent25','https://github.com/merlresearch/unified-source-separation','https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE','https://github.com/NVIDIA/CleanUNet','https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS','','전체 결과: 이름 | PESQ-WB | SNR dB | 선호 기준 대비 PESQ | 선호 기준 대비 SNR']
 lines += [f"{r['candidate']} | {r['mean_pesq_wb']:.8f} | {r['mean_snr_db']:.8f} | {r['delta_pesq_vs_preferred']:+.8f} | {r['delta_snr_vs_preferred']:+.8f}" for r in rows]
 report=R/'experiment_report_20261128d.txt';report.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
 for file in ['experiment_report_20261128d.txt','round_20261128d.json','listening_preference.json','current_status.json']:
  shutil.copy2(R/file,out/file)
 scripts=sorted(set(list(R.glob('*_r4.py'))+list(R.glob('r4_*.py'))+[R/n for n in ['r3_context_delta.py','r3_neighbor_context.py','new_model_fusion.py','contrast_candidates.py','ensemble_recipe.py','evaluate.py','score_round.py','evaluate_fidelity.py','quality_proxy.py']]))
 script_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts if p.exists()}
 (out/'research_source_hashes.json').write_text(json.dumps(script_hashes,indent=2))
 for name,label in [(PREFERRED,'preferred'),(REVIEW,'review')]:
  folder=R/'runs'/name;meta=read(folder/'inference_complete.json');names=sorted(meta['input_files'])
  manifest={'candidate':name,'role':label,'files':164,'metrics':metrics(name),'provided_clean_included':False,'not_installable_submission_package':True,'user_listening_approved_on_two_clips':label=='preferred','sha256':{n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in names}}
  (out/f'{label}_manifest.json').write_text(json.dumps(manifest,indent=2))
  dest=out/f"{label}_{metrics(name)['mean_pesq_wb']:.4f}_outputs.zip"
  with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
   for n in names:z.write(folder/n,'output/'+n)
   for f in ['evaluation.json','per_file_scores.json','inference_complete.json','fidelity_scores.json','quality_proxy_stride1.json']:
    z.write(folder/f,'metrics/'+f)
   z.write(out/f'{label}_manifest.json','manifest.json');z.write(report,report.name)
  with zipfile.ZipFile(dest) as z:
   assert z.testzip() is None and len([n for n in z.namelist() if n.startswith('output/') and n.endswith('.wav')])==164
 print(json.dumps({'fully_scored':len(rows),'preferred':PREFERRED,'review':REVIEW,'pesq':best['mean_pesq_wb'],'snr':best['mean_snr_db'],'deliverables':str(out)},ensure_ascii=False))
if __name__=='__main__':main()
