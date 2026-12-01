"""Summarise completed outputs and scores only; never opens supplied references."""
import sys
from pathlib import Path
import json,math,shutil,hashlib
R=Path(__file__).resolve().parent
BASE='r2_safe_balanced50'

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    b=read(R/'runs'/BASE/'evaluation.json')
    baseline={x['file']:x for x in read(R/'runs'/BASE/'per_file_scores.json')}
    excluded={'r3_bsrnn_medium','r3_bsrnn_xlarge'}
    folders=sorted({p.parent for pattern in ['r3_*/evaluation.json','new_r3_*/evaluation.json'] for p in (R/'runs').glob(pattern) if p.parent.name not in excluded})
    rows=[]
    for folder in folders:
        j=read(folder/'evaluation.json');m=read(folder/'inference_complete.json');per=read(folder/'per_file_scores.json')
        assert j['files']==164 and j['excluded_files']==0 and j['all_io_checks_passed'] and not j['reference_gain_or_time_fitted']
        assert m['complete'] and m['provided_clean_used_in_inference'] is False and len(per)==164
        assert {x['file'] for x in per}==set(baseline)
        assert math.isclose(sum(x['pesq_wb'] for x in per)/164,j['mean_pesq_wb'],abs_tol=1e-10)
        assert math.isclose(sum(x['snr_db'] for x in per)/164,j['mean_snr_db'],abs_tol=1e-10)
        dp=[x['pesq_wb']-baseline[x['file']]['pesq_wb'] for x in per]
        ds=[x['snr_db']-baseline[x['file']]['snr_db'] for x in per]
        row={'candidate':folder.name,**j,'delta_pesq':j['mean_pesq_wb']-b['mean_pesq_wb'],'delta_snr_db':j['mean_snr_db']-b['mean_snr_db'],'files_pesq_improved':sum(v>0 for v in dp),'files_snr_improved':sum(v>0 for v in ds),'worst_file_delta_pesq':min(dp),'worst_file_delta_snr_db':min(ds)}
        for file,key in [('fidelity_scores.json','fidelity'),('quality_proxy_stride1.json','quality_proxy')]:
            if (folder/file).exists():
                val=read(folder/file);row[key]=val.get('summary',val)
        rows.append(row)
    rows.sort(key=lambda x:x['mean_pesq_wb'],reverse=True)
    eligible=[r for r in rows if r['mean_snr_db']>=b['mean_snr_db']]
    best=eligible[0]
    checks=['','음성 보존과 보조 음질 진단 (모두 완성 출력 후 평가):']
    for name in [BASE,best['candidate'],'r3_ctx_consensus_3']:
        folder=R/'runs'/name
        if (folder/'fidelity_scores.json').exists():
            f=read(folder/'fidelity_scores.json')['summary']
            checks.append(f"{name}: STOI {f['mean_stoi']:.8f}; 활동 음성 평균 레벨차 {f['mean_active_level_difference_db']:.8f} dB")
        if (folder/'quality_proxy_stride1.json').exists():
            q=read(folder/'quality_proxy_stride1.json')['summary']
            checks.append(f"  DNSMOS 추정 SIG {q['mean_SIG']:.8f}, BAK {q['mean_BAK']:.8f}, OVRL {q['mean_OVRL']:.8f}")
    checks += [f"수치 최고 후보의 파일별 PESQ 최악 변화: {best['worst_file_delta_pesq']:+.8f}; SNR 최악 변화: {best['worst_file_delta_snr_db']:+.8f} dB",'목소리 크기와 STOI는 거의 유지되었으나 DNSMOS 추정은 뚜렷하게 좋아지지 않았음. 모든 파일의 잡음 제거 개선 또는 청취 음질 개선이 확인된 것은 아님.','실행기 제한: 이웃 문맥 실험 코드는 164개·16 kHz·3초의 알려진 구간 파일명 형식을 전제로 한 연구용이며 일반 제출용 실행기가 아님. 구간 번호가 인식되지만 이웃이 없는 경우에만 반사 문맥으로 대체함. 일반 파일명과 다양한 파일 길이·채널 처리는 제출 전 별도 구현과 검증이 필요함.']
    plan=read(R/'round_20261128c.json')
    plan.update({'status':'completed','fully_scored_candidates':len(rows),'files_per_candidate':164,'first_target_achieved':best['mean_pesq_wb']>=3.5,'ultimate_target_achieved':best['mean_pesq_wb']>=3.6,'best_numeric_with_baseline_snr':best['candidate'],'best_mean_pesq_wb':best['mean_pesq_wb'],'best_mean_snr_db':best['mean_snr_db'],'working_baseline_unchanged':BASE,'selection':'Global Validation means only. No per-file reference-based selection. New numeric best is experimental pending listening.','excluded_diagnostics':{'candidates':sorted(excluded),'reason':'Uncalibrated public model outputs saturated PCM16. Replaced by _level runs that adjust gain before saving using Noisy-derived baseline RMS, never Clean.'},'methods_tested':['Three official BSRNN models: 16.9M DNS, 104M DNS+WHAMR, 104M DNS','Waveform, magnitude, phase-preserving and smooth-envelope model fusions','Coherence-gated phase correction retaining baseline magnitudes','All-expert consensus attenuation with spectral-peak protection','Filename-adjacent Noisy-only context, target crop, bounded differential transfer'],'limitations':['No 3.5/3.6 claim unless full 164-file mean reaches target.','DNSMOS is an estimate, not a human listening result. Tiny changes do not establish audible improvement.','Context uses filename adjacency as a hypothesis. Hidden files may not expose such grouping; fallback is reflection.','Improved means do not imply every file is better or all noise removed.','No held-out new hidden data was available.'],'results':rows})
    (R/'round_20261128c.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['2차 챌린지 추가 실험 — 2026-11-28','',f"고정 기준: PESQ-WB {b['mean_pesq_wb']:.10f}, SNR {b['mean_snr_db']:.10f} dB",f"조건: Validation 164개 전체의 파일별 점수 산술평균. 제외 0개. 완성 출력 후 독립 채점.",f"완료 후보: {len(rows)}개 (포화 오류 진단 출력 2종 별도 제외)",f"기준 SNR 이상인 새 후보 중 최고: {best['candidate']}",f"PESQ-WB {best['mean_pesq_wb']:.10f}, SNR {best['mean_snr_db']:.10f} dB",f"1차 목표 3.5 달성: {plan['first_target_achieved']}; 최종 목표 3.6 달성: {plan['ultimate_target_achieved']}",'','규칙 준수: 제공 Clean은 독립 평가 프로세스에서 수치 채점에만 사용. 학습·추론·음량/지연 보정·청취·파형/스펙트로그램 분석에 사용하지 않음. 제공 답안 코드는 열지 않음. 공개 외부 모델과 공개 구현은 사용. GitHub 수정 없음.','기존 3.4349 기준은 덮어쓰지 않았으며 새 후보는 연구 결과로 보존.','','새 방법과 결과:','BSRNN 3종을 정확한 공개 가중치로 로드하고 16 kHz STFT 및 입력 분산 정규화를 적용. 첫 출력은 크기가 커 PCM 포화를 발견하여 제외. 저장 전 Noisy에서 얻은 기존 후보 RMS로 크기를 맞추어 재실행. Clean 기반 음량 맞춤 없음.','독립 모델 결합, 위상 보정, 합의 기반 제한적 억제를 비교. 추가 Noisy 문맥은 같은 발화 접두어와 인접 구간 번호를 사용하며 실제 연속성이 보장된다는 뜻은 아님. 대상 구간만 잘라서 채점하고 변화량만 기준에 제한적으로 반영.','','해석의 한계:','STOI와 DNSMOS의 작은 차이로 체감 음질 향상이나 완전한 잡음 제거를 보장할 수 없음. 파일별 하락도 있음. 반복 Validation 비교로 선택했으므로 히든 테스트 성능은 미확인. 이웃 파일 문맥은 파일명에 의존하며 일반 파일에는 반사 문맥을 사용.','','공식 출처:','BSRNN 및 공개 가중치: https://github.com/Emrys365/se-scaling','MP-SENet 공식 구현: https://github.com/yxlu-0102/MP-SENet','DNSMOS 공식 구현: https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS','BSRNN 모델별 다운로드 URL, 버전, SHA-256은 external/checkpoints/BSRNN_*/source.json에 보관.','','전체 채점표 (이름 | PESQ-WB | 평균 SNR dB | 기준 대비 PESQ | 기준 대비 SNR):']
    lines += [f"{x['candidate']} | {x['mean_pesq_wb']:.8f} | {x['mean_snr_db']:.8f} | {x['delta_pesq']:+.8f} | {x['delta_snr_db']:+.8f}" for x in rows]
    report=R/'experiment_report_20261128c.txt';report.write_text('\n'.join(lines+checks)+'\n',encoding='utf-8-sig')
    old=R/'current_status_before_20261128c.json'
    if not old.exists():shutil.copy2(R/'current_status.json',old)
    status={'date_kst':'2026-11-28','working_baseline':BASE,'baseline_mean_pesq_wb':b['mean_pesq_wb'],'baseline_mean_snr_db':b['mean_snr_db'],'first_target_mean_pesq_wb':3.5,'target_mean_pesq_wb':3.6,'target_achieved':plan['ultimate_target_achieved'],'first_target_achieved':plan['first_target_achieved'],'new_numeric_review_candidate':best['candidate'],'review_mean_pesq_wb':best['mean_pesq_wb'],'review_mean_snr_db':best['mean_snr_db'],'new_outputs_fully_scored':len(rows),'files_per_evaluation':164,'provided_clean_use':'Post-output numerical scoring only','provided_answer_code_opened':False,'github_modified_this_round':False,'details':'round_20261128c.json','human_listening_feedback':'Not yet available for new round; original baseline retained'}
    (R/'current_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps({'candidates':len(rows),'best':best['candidate'],'pesq':best['mean_pesq_wb'],'snr':best['mean_snr_db'],'report':str(report)}))

if __name__=='__main__':main()
