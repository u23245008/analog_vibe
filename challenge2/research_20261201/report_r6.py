"""Snapshot completed R6 results without touching ongoing R7 state."""
import sys
from pathlib import Path
import json,hashlib,subprocess
R=Path(__file__).resolve().parent;out=R/'deliverables_20261128f';out.mkdir(exist_ok=True)
j=json.loads((R/'round_20261128f.json').read_text());assert j['new_outputs_fully_scored']==199
names=['r5_final_merge_envelope100','r6_gap_predictor_magnitude25','r6_band_50_25_10','pcs_10_r6_free_down60_smooth0'];rows=[]
for n in names:
 e=json.loads((R/'runs'/n/'evaluation.json').read_text());f=json.loads((R/'runs'/n/'fidelity_scores.json').read_text())['summary'];q=json.loads((R/'runs'/n/'quality_proxy_stride1.json').read_text())['summary'];rows.append({'candidate':n,**e,'fidelity':f,'quality_proxy':q})
text='2026-11-28 R6 추가 실험 결과 (R7 학습 전 기록)\n\n'
text+='제공 Clean은 모든 출력 WAV가 저장된 후 별도 채점 과정에만 사용했다. 제공 Train/Validation Clean을 학습, 가상 정답, 손실, 필터 또는 음량 추정에 사용하지 않았다. 제공된 답안 코드는 읽지 않았다. GitHub 업로드나 사용자 저장소 수정도 하지 않았다. R6에서는 신규 학습 없이 공개 사전학습 모델과 Noisy 통계를 이용한 처리만 비교했다.\n\n'
text+='199개 처리 설정 각각에 대해 Validation 164개 전체를 PESQ-WB 16 kHz와 파일별 SNR의 산술평균으로 평가했다. 제외 파일 0개이며 모든 출력의 파일명·샘플링 주파수·채널 수·샘플 수 검사를 통과했다. Clean 기준의 파일별 이득·시간 정렬 보정은 하지 않았다.\n\n'
text+='후보 | 평균 PESQ-WB | 평균 SNR(dB) | STOI\n'
for r in rows:text+=f"{r['candidate']} | {r['mean_pesq_wb']:.7f} | {r['mean_snr_db']:.7f} | {r['fidelity']['mean_stoi']:.7f}\n"
text+='\n3.6218 후보는 사용자에게 선호 확인을 받았다. 청취 범위는 최저 후보 PESQ 구간과 기준보다 PESQ가 내려간 구간 두 개이며, 전체 164개를 사람이 청취한 것은 아니다. 숫자만 가장 높은 3.6241 후보의 SNR은 이전 3.5553 기준보다 높지만 새 선호 후보 3.6218보다 낮다. 목표 3.7에는 도달하지 못했다. 히든 테스트 결과는 없다.\n\n'
text+='효과가 가장 좋았던 방식은 공개 GAP-URGENet의 예측기와 기존 3.5553 출력의 주파수별 파워를 결합하고, 기존 위상과 Noisy 유래 RMS를 유지하는 방법이다. 3.6218 후보는 700/3000 Hz를 중심으로 부드럽게 나눈 저·중·고역에 예측기 비중 0.5/0.25/0.1을 적용한다. 어느 대역도 잘라내지 않는다. 3.6241 후보는 예측기가 적은 에너지를 제시하는 성분에 억제를 더 적용한 뒤 약한 스펙트럼 대비 보정을 한다.\n\n'
text+='추가 비교에는 TF-Locoformer 입력 위치 이동, 여러 예측기의 불일치에 따른 억제·위상 보정, UNIVERSE++ 확산 및 보조 출력, GAP-URGENet 전체 생성·예측 결합, 기존 출력으로 예측 채널을 대체한 PostNet, 비대칭 억제, 예측기 앙상블과 위상·크기 결합을 포함했다. 전체 모델이나 더 강한 억제를 적용했다고 항상 좋아지지는 않았으며, 목표보다 낮거나 SNR/음질 지표가 나빠진 설정은 주력 후보로 채택하지 않았다.\n\n'
text+='DNSMOS P.835 값은 실제 사람의 MOS가 아닌 모델 추정치다. 3.6126에서 3.6218로 바꿀 때 SIG/BAK/OVRL 평균은 각각 '
a=rows[1]['quality_proxy'];b=rows[2]['quality_proxy'];text+=f"{a['mean_SIG']:.6f}/{a['mean_BAK']:.6f}/{a['mean_OVRL']:.6f} → {b['mean_SIG']:.6f}/{b['mean_BAK']:.6f}/{b['mean_OVRL']:.6f}였다. 평균 음량도 거의 같지만 모든 파일의 완벽한 잡음 제거를 입증하는 수치는 아니다.\n\n"
text+='공개 구현 및 가중치 출처:\nhttps://github.com/Xiaobin-Rong/gap-urgenet\nhttps://huggingface.co/Xiaobin-Rong/gap-urgenet (revision f1916ff86b83777e2c3e7ecae8752a04b8d88d41)\nhttps://github.com/line/open-universe\nhttps://huggingface.co/line-corporation/open-universe/tree/plusplus (tag revision 9b6704c2c28285e69cc108229cb7c7fe1b9ec18e)\nhttps://github.com/merlresearch/tf-locoformer\nhttps://github.com/RoyChao19477/SEMamba (기존 PCS 참고 구현; 독립적인 RMS 보존 변형)\n\n'
text+='GAP-URGENet: Rong, X.; Wang, Y.; Wang, Z.; Lu, J. (2026), A Generative-Predictive Fusion Framework for Universal Speech Enhancement, DOI 10.1109/ICASSP55912.2026.11463702.\nUNIVERSE++: Scheibler, R.; Fujita, Y.; Shirahata, Y.; Komatsu, T. (2024), Universal Score-based Speech Enhancement with High Content Preservation, https://arxiv.org/abs/2406.12194.\n\n'
text+='공식 신경망의 가중치는 엄격히 검사해 불러왔고 ESPnet의 기반 클래스·활성 함수 조회를 동등한 PyTorch 연산으로 연결했다. 큰 GAP 모델은 FP16 계산을 사용했으며 한 Noisy 구간에서 FP32 출력 대비 상대 RMS 오차 약 0.00145를 확인했다. 공식 CUDA 벤치마크 전체와의 동등성을 검증한 것은 아니다. 현재 실행기는 연구용 고정 Validation 경로와 164개 조건을 사용하므로 이 폴더는 새 제출용 통합 프로그램이 아니다.\n'
(R/'experiment_report_20261128f.txt').write_text(text,encoding='utf-8-sig');(out/'experiment_report_20261128f.txt').write_text(text,encoding='utf-8-sig');(out/'selected_results.json').write_text(json.dumps(rows,indent=2));(out/'round_20261128f.json').write_text(json.dumps(j,indent=2))
scripts=sorted(set(R.glob('*r6*.py'))|set(R.glob('r6_*.py'))|{R/n for n in ['start_round_f.py','contrast_candidates.py','r4_decoupled_fusion.py','ensemble_recipe.py','evaluate.py','evaluate_fidelity.py','score_round.py','quality_proxy.py','make_listening_r5.py']})
(out/'source_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},indent=2))
print(json.dumps({'report':str(R/'experiment_report_20261128f.txt'),'numerical_configurations':199,'human_preferred':'r6_band_50_25_10','highest_numerical':'pcs_10_r6_free_down60_smooth0','target_37_achieved':False}))
