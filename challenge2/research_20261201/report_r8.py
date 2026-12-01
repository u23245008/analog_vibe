"""Summarize completed outputs and numerical scores; no audio is read."""
import sys
from pathlib import Path
import json,hashlib,subprocess,statistics
R=Path(__file__).resolve().parent;baseline='r6_band_50_25_10';out=R/'deliverables_20261128h';out.mkdir(exist_ok=True)
rows=[]
for d in sorted((R/'runs').glob('r8_*')):
 if not (d/'evaluation.json').exists():continue
 m=json.loads((d/'inference_complete.json').read_text());e=json.loads((d/'evaluation.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'] and e['files']==164 and e['all_io_checks_passed'] and e['excluded_files']==0
 assert len(list(d.glob('*.wav')))==164
 assert max(p.stat().st_mtime for p in d.glob('*.wav')) <= (d/'inference_complete.json').stat().st_mtime <= (d/'evaluation.json').stat().st_mtime
 rows.append({'candidate':d.name,**e})
rows.sort(key=lambda e:e['mean_pesq_wb'],reverse=True);best=rows[0];base=json.loads((R/'runs'/baseline/'evaluation.json').read_text())
repo=R.parent/'analog_vibe';head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip();status=subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True)
assert head=='0d9e49bc91ef6f5f8b217579667284ec56a4c49a' and not status
audit=json.loads((R/'noisy_adaptation_r8/parameter_provenance_audit.json').read_text());assert audit['passed'] and not audit['provided_clean_audio_used']
old={r['file']:r for r in json.loads((R/'runs'/baseline/'per_file_scores.json').read_text())};new=json.loads((R/'runs'/best['candidate']/'per_file_scores.json').read_text())
groups={}
for r in new:
 s=r['file'].split('_')[0];g=groups.setdefault(s,[]);g.append({'pesq_delta':r['pesq_wb']-old[r['file']]['pesq_wb'],'snr_delta':r['snr_db']-old[r['file']]['snr_db']})
group_audit={k:{'files':len(v),'mean_pesq_delta':statistics.mean(x['pesq_delta'] for x in v),'mean_snr_delta':statistics.mean(x['snr_delta'] for x in v)} for k,v in groups.items()}
summary={'date_kst':'2026-11-28','human_preferred':baseline,'human_preferred_scores':base,'new_numeric_best':best,'r8_complete_configurations':len(rows),'files_per_evaluation':164,'target_mean_pesq_wb':3.7,'target_achieved':best['mean_pesq_wb']>=3.7,'provided_clean_use':'Independent post-output numerical scoring only','provided_answer_code_opened':False,'github_modified':False,'repository_head':head,'training_audit_passed':True,'groups':group_audit,'new_best_pesq_improved_files':sum(r['pesq_wb']>old[r['file']]['pesq_wb'] for r in new),'new_best_snr_improved_files':sum(r['snr_db']>old[r['file']]['snr_db'] for r in new),'all_results':rows}
for field,filename in [('fidelity','fidelity_scores.json'),('quality_proxy','quality_proxy_stride1.json')]:
 summary[field]={n:json.loads((R/'runs'/n/filename).read_text())['summary'] for n in [baseline,best['candidate']]}
(out/'results.json').write_text(json.dumps(summary,indent=2));(R/'round_20261128h.json').write_text(json.dumps(summary,indent=2))
current=json.loads((R/'current_status.json').read_text());current.update({'status':'R8 completed; preferred baseline retained pending listening feedback','details':'round_20261128h.json','target_achieved':summary['target_achieved'],'current_numeric_best':best['candidate'],'numeric_best_mean_pesq_wb':best['mean_pesq_wb'],'numeric_best_mean_snr_db':best['mean_snr_db'],'r8_complete_configurations':len(rows)})
(R/'current_status.json').write_text(json.dumps(current,indent=2))
text='2026-11-28 R7/R8 추가 실험 결과\n\n'
text+='제공 Clean은 후보의 전체 164개 출력 저장 후 별도 수치 채점에만 사용했다. Train Clean/Validation Clean을 학습·교사·가상 정답·필터 추정에 사용하지 않았다. 제공된 모범답안 코드는 읽지 않았다. GitHub는 수정하지 않았다.\n\n'
text+=f"사용자가 청취로 선호한 기준: PESQ {base['mean_pesq_wb']:.7f}, SNR {base['mean_snr_db']:.7f} dB ({baseline}).\n새 수치 최고: PESQ {best['mean_pesq_wb']:.7f}, SNR {best['mean_snr_db']:.7f} dB ({best['candidate']}).\nR8 완료 설정: {len(rows)}개, 각 164파일 전체 평가, 제외 파일 0. PESQ 3.7 달성: {summary['target_achieved']}.\n\n"
text+='R7에서는 공개 GAP Predictor와 TF-Locoformer가 Train Noisy만 처리한 추정 음성·잔여 잡음을 이용해 192개 가상 데이터 쌍을 만들었다. 제공 Clean을 사용한 실제 정답 쌍이 아니다. 168개를 학습에, 24개를 Noisy 기반 가상 손실 검증에 사용했다. 실제 Validation 음성은 학습에 사용하지 않았다. 잔여 잡음과 추정 음성을 서로 다른 파일끼리 재조합했고, 약한 원 관측 추가·추정 음성과 잡음의 상관 완화·identity 학습을 적용했다.\n\n'
text+='R7은 마지막 attention 및 출력 계층만, R8은 공개 예측기의 전체 22,087,196개 파라미터를 128회 업데이트했다. R8 학습률은 1e-5, 입력 길이는 16,384샘플, 배치 1, 학생 EMA 0.99이다. 체크포인트 선택에는 실제 PESQ가 아닌 보류된 Noisy 가상 데이터 손실만 사용했다. 파라미터 변경 및 가중치 출처 감사를 통과했다.\n\n'
text+='공개 예측기에서 ISTFT 길이가 지정되지 않아 마지막 128샘플이 0으로 채워지는 처리를 발견했다. length=n_samples를 지정한 별도 실행기를 만들었다. Noisy 항등 변환과 원 공개 forward 비교로 앞부분이 일치함을 확인했다. 원 공개 소스는 수정하지 않았다. 같은 학습 모델의 원 길이 처리와 수정 처리를 별도 164개 출력으로 채점했다.\n\n'
text+='또 다른 경로는 Train Noisy에서 공개 모델이 추정한 잔여 잡음을 저장하고, 새 Noisy의 잔여 잡음과 상관·시간 위치를 비교하는 방식이다. 상관 임계값 0.55, 최소 중첩 1초로 99파일이 일치했으며, 미일치 65파일은 고정된 기존 출력을 사용한다. 정답 채점 수치로 파일별 처리 방식을 고르지 않았다. 추정 잡음에는 음성 오차가 섞일 수 있어 감쇠 크기와 coherence를 제한했다. 같은 추정 잡음의 75%를 Noisy 입력에서 먼저 빼고 공개 예측기에 넣는 실험도 포함했다.\n\n'
text+='전체 결과: 후보 | 평균 PESQ-WB | 평균 SNR(dB)\n'
for row in rows:text+=f"{row['candidate']} | {row['mean_pesq_wb']:.7f} | {row['mean_snr_db']:.7f}\n"
text+='\n평균 수치 개선이 모든 파일의 잡음·음질 개선을 보장하지 않는다. 새 최고 후보는 사용자 선호가 확인된 기준을 자동 대체하지 않는다. 청취 자료에는 Noisy와 처리 출력만 포함했고 Clean은 포함하지 않았다. 본 기록은 공개 Validation에서 전역 처리 설정을 비교한 결과이며 히든 테스트 결과는 없다. 실행기는 연구용이며 새 제출용 패키지는 아직 만들지 않았다.\n\n'
f0,f1=[summary['fidelity'][n] for n in [baseline,best['candidate']]];q0,q1=[summary['quality_proxy'][n] for n in [baseline,best['candidate']]]
text+=f"STOI: {f0['mean_stoi']:.7f} → {f1['mean_stoi']:.7f}. 평균 말소리 활동 구간 레벨 차이: {f0['mean_active_level_difference_db']:.7f} → {f1['mean_active_level_difference_db']:.7f} dB.\n"
text+=f"DNSMOS 추정 SIG/BAK/OVRL: {q0['mean_SIG']:.7f}/{q0['mean_BAK']:.7f}/{q0['mean_OVRL']:.7f} → {q1['mean_SIG']:.7f}/{q1['mean_BAK']:.7f}/{q1['mean_OVRL']:.7f}. 사람의 실제 MOS가 아니며, 잡음 품질 추정치 BAK는 소폭 하락했다. 말소리·전체 추정치가 유지된 것과 모든 파일의 잔여 잡음이 더 줄었다는 것은 구분해야 한다.\n\n"
text+='참고: RemixIT, Tzinis et al. (2022), https://arxiv.org/abs/2202.08862 ; SNOAR, Cornell & Maciejewski (2026), https://arxiv.org/html/2610.20863v1 ; 공개 GAP 구현 https://github.com/Xiaobin-Rong/gap-urgenet ; TF-Locoformer https://github.com/merlresearch/tf-locoformer . 원리를 참고한 독립적인 변형이며 논문의 전체 구현을 그대로 재현한 것은 아니다.\n'
(R/'experiment_report_20261128h.txt').write_text(text,encoding='utf-8-sig');(out/'experiment_report_20261128h.txt').write_text(text,encoding='utf-8-sig')
sources=['prepare_teacher_r7.py','train_noisy_r7.py','train_noisy_r8.py','infer_student_r8.py','audit_student_r8.py','finish_student_r8.py','probe_train_noise_r8.py','cancel_train_noise_r8.py','infer_trainbank_r8.py','finish_trainbank_r8.py','report_r8.py','ensemble_recipe.py','r8_join_recipe.json','r6_calibrate_and_fuse.py','infer_gap_r6.py','evaluate.py','score_round.py','evaluate_fidelity.py','quality_proxy.py']
(out/'source_hashes.json').write_text(json.dumps({n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in sources},indent=2));print(json.dumps({k:v for k,v in summary.items() if k not in ['all_results','groups','human_preferred_scores']}))
