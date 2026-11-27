import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Summarize already saved numeric metrics; no waveform or Clean access."""
from pathlib import Path
import json,hashlib,subprocess
R=Path(__file__).resolve().parents[1]
def main():
 rows=[]
 for p in (R/'runs').glob('*/evaluation.json'):
  s=json.loads(p.read_text());assert s['files']==164 and s['all_io_checks_passed'] and s['excluded_files']==0
  rows.append({'candidate':p.parent.name,**s})
 rows.sort(key=lambda s:s['mean_pesq_wb'],reverse=True)
 quality=[]
 for p in (R/'runs').glob('*/quality_proxy_stride6.json'):quality.append(json.loads(p.read_text())['summary'])
 candidates=[s for s in rows if s['candidate']!='noisy_identity' and not s['candidate'].startswith('pcs_') and s['mean_snr_db']>=17.5]
 status={'date_kst':'2026-11-26','policy':'Provided Clean: numerical scoring only after all output WAVs are saved; no provided answer code inspected','legacy_results_reused':False,'legacy_directory_still_exists':(R.parent/'challenge2_research').exists(),'github_modified':False,'fully_scored_candidates':len(rows),'best_candidate':rows[0]['candidate'],'best_mean_pesq_wb':rows[0]['mean_pesq_wb'],'best_mean_snr_db':rows[0]['mean_snr_db'],'target_mean_pesq_wb':3.5,'target_achieved':rows[0]['mean_pesq_wb']>=3.5,'voice_preservation_comparison_candidate':candidates[0]['candidate'],'listening_quality_verified':False,'results':rows,'quality_proxy_subset_results':quality,'quality_proxy_limit':'28 fixed files, non-intrusive model estimate; not human listening MOS','validation_limit':'Public Validation used for model/parameter selection; hidden-test score is unknown','unscored_probe':'SEMamba portable backend: partial output only, no full-set mean reported'}
 assert not status['legacy_directory_still_exists']
 if (R/'runs/semamba_vd_fused/evaluation.json').exists():
  status['unscored_probe']='Earlier portable-backend probes remain incomplete; semamba_vd_fused is a separately completed and scored full-set run.'
 preference=R/'listening_preference.json'
 if preference.exists():status['user_listening_preference']=json.loads(preference.read_text(encoding='utf-8'))
 (R/'current_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
 lines=['새 조건 2차 챌린지 실험 결과 (2026-11-26)','',f'전체 Validation 164개 평가 완료 후보: {len(rows)}개',f"점수 최고: {rows[0]['candidate']}, PESQ-WB {rows[0]['mean_pesq_wb']:.4f}, SNR {rows[0]['mean_snr_db']:.4f} dB",f"보정 없는 음성 보존 비교 후보: {candidates[0]['candidate']}, PESQ-WB {candidates[0]['mean_pesq_wb']:.4f}, SNR {candidates[0]['mean_snr_db']:.4f} dB",'','제공된 답안 코드는 열지 않았습니다. 제공된 Clean은 모든 출력 WAV 저장 후 독립 evaluate.py 채점에만 사용했습니다.','이전 Clean 학습 결과는 재사용하지 않았으며, 외부 사전학습 가중치를 사용했습니다. GitHub는 변경하지 않았습니다.','정답 기반 파일별 가중치 선택, 음량/시간 보정, 파일 제외는 하지 않았습니다.','청취 비교 전이므로 실제 음질 개선을 단정하지 않습니다. 히든 테스트 점수는 알 수 없습니다.','','후보 / 평균 PESQ-WB / 평균 SNR(dB)']
 lines += [f"{s['candidate']} / {s['mean_pesq_wb']:.6f} / {s['mean_snr_db']:.6f}" for s in rows]
 lines+=['','음질 추정은 별도 28개 고정 표본의 DNSMOS P.835 결과이며 사람의 청취 점수가 아닙니다.']
 for q in quality:lines.append(f"{q['candidate']}: SIG {q['mean_SIG']:.4f}, BAK {q['mean_BAK']:.4f}, OVRL {q['mean_OVRL']:.4f}")
 if (R/'runs/semamba_vd_fused/evaluation.json').exists():lines+=['','SEMamba의 fused CPU/GPU 경로 전체 평가가 완료됐습니다. 이전 부분 실행 결과를 평균 점수로 사용하지 않았습니다.']
 else:lines+=['','SEMamba 전체 평가는 아직 완료되지 않았습니다. 부분 파일에서 평균을 추정하지 않았습니다.']
 for name in ['RESULTS.txt','experiment_report.txt']:(R/name).write_text('\n'.join(lines),encoding='utf-8')
 if preference.exists():
  pref=json.loads(preference.read_text(encoding='utf-8'));lines[2:2]=[f"사용자 선호 후보: {pref['preferred_candidate']} (PESQ {pref['mean_pesq_wb']:.4f}, SNR {pref['mean_snr_db']:.4f} dB)"]
  for name in ['RESULTS.txt','experiment_report.txt']:(R/name).write_text('\n'.join(lines),encoding='utf-8')
 (R/'README.txt').write_text('새 조건 2차 챌린지 연구 작업 공간\n\n최신 점수/비교 결과: RESULTS.txt, current_status.json\n사용자 청취 선호: listening_preference.json\n원본/기준/새 후보 청취 파일: listening_comparison/ (선정 기준 manifest.json)\n데이터 사용 규칙: DATA_POLICY.json\n이전 Clean 학습 결과 삭제 기록: reset_record.json\n외부 모델 출처와 해시: external/provenance.json, external/experiment_sources.json\n\n제공된 Clean은 모든 출력 저장 후 evaluate.py에서 수치 채점에만 사용합니다.\n제공된 답안 코드는 열지 않습니다. 이전 Clean 학습 모델은 재사용하지 않습니다.\nGitHub는 변경하지 않았습니다.\n',encoding='utf-8')
 print(json.dumps({k:v for k,v in status.items() if k not in ['results','quality_proxy_subset_results']},indent=2))
if __name__=='__main__':main()
