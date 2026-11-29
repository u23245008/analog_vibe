# 상하이조 — 2026-11-29 연구 스냅샷

> 새 음성 처리 실행기가 상위 폴더에 추가됐습니다. [루트 안내](../../README.md)의 `main.py`를 사용합니다. 아래 문서는 원래 연구 스냅샷과 저장된 산출물의 설명이며, `reconstruct_baseline.py`는 계속 산출물 재구성 전용입니다.

**연구 기준은 `r11_joint_r11`, 평균 PESQ-WB 3.6899931140 / SNR 19.9830852619 dB로 고정합니다.** 제공 Validation 164개 전체에 동일 가중치를 적용한 수치이며, 히든 테스트 점수는 아닙니다. 이번 추가 실험에서 목표 PESQ 3.8은 달성하지 못했습니다. 3.8 달성 후 다음 목표는 4.0입니다.

이 폴더는 연구 코드·선택 가중치·실험 기록·고정 Validation 산출물의 스냅샷입니다. **새로운 Noisy 입력을 받아 3.6900 알고리즘 전체를 실행하는 범용 제출 패키지는 아직 아닙니다.** 상위 `../denoise.py`는 이전 3.3556 실행기이며 이 스냅샷의 점수를 내는 명령으로 안내하지 않습니다. 원본 Noisy/Clean WAV, 과제 답안 코드, 가상 환경, 대용량 학습 캐시 및 채택하지 않은 외부 모델 가중치는 새 스냅샷에 넣지 않았습니다.

## 주요 결과

| 구분 | 후보 | 평균 PESQ-WB | 평균 SNR(dB) |
|---|---|---:|---:|
| 유지하는 기준 | `r11_joint_r11` | 3.6899931140 | 19.9830852619 |
| Noisy 추가 학습·결합 | `r13_joint_a10_p100` | 3.6903354482 | 19.9835261685 |
| 추가 학습·말소리 크기 보정 | `r13_joint_native_power_s100` | 3.6903478329 | 20.6071565488 |

최고 수치의 PESQ 상승은 약 0.00035로 작습니다. SNR 상승은 Noisy로 추정한 말소리 크기 보정의 영향을 포함하며, 잡음 제거 자체가 확실히 향상됐다는 뜻으로 해석하지 않습니다. 새 후보로 기준을 교체하지 않았고, 새로운 청취 승인이나 모든 잡음에서의 개선을 주장하지 않습니다.

- 전체 완료 실험 **1,356개 설정**: [summary.csv](results/summary.csv), [summary.json](results/summary.json)
- 마지막 추가 실험 **116개 설정**: [round_results.json](research_r16/round_results.json)
- 기준 평가: [evaluation.json](runs/r11_joint_r11/evaluation.json), [파일별 수치](runs/r11_joint_r11/per_file_scores.json)
- 기준 출력 164개: [baseline_3.6900_validation_output.zip](artifacts/baseline_3.6900_validation_output.zip)
- 학습 가중치·해시·포함 범위: [snapshot_manifest.json](snapshot_manifest.json)

전체 실험에는 실패한 설정, 비채택 모델 및 파라미터 조합도 포함합니다. 1,356개의 서로 다른 알고리즘을 의미하지 않습니다. 이전 연구 기록의 목표·선호 버전·GitHub 미수정 표현은 각각 그 실험 시점의 상태입니다. 현재 기준과 판단은 이 문서와 `snapshot_manifest.json`을 따릅니다.

## 기준 출력 재구성 검증

`reconstruct_baseline.py`는 저장된 **Noisy 유래 중간 추정 결과 3종**에 마지막 크기·위상 결합과 기존 Noisy 기반 분기를 다시 적용합니다. 정답 파형이나 파일별 점수를 읽지 않으며, 완성 출력의 SHA-256으로 동일성을 확인합니다. 기존 Validation 산출물의 재현 검사로만 사용합니다.

저장소 루트, Python 3.13 기준:

Windows에서 깊은 폴더에 저장하면 일부 공개 구현의 긴 파일 경로가 Git의 기본 제한에 걸릴 수 있습니다. 처음 내려받을 때 아래 옵션을 사용합니다. 기존 복사본은 해당 저장소에서 `git config core.longpaths true`로 설정합니다.

```powershell
git -c core.longpaths=true clone --branch challenge2/baseline-3.6900-research-20261129 https://github.com/u23245008/analog_vibe.git
cd analog_vibe
```

```powershell
git lfs install
git lfs pull
python -m pip install -r challenge2/research_20261129/requirements-artifact.txt
python challenge2/research_20261129/reconstruct_baseline.py --output challenge2/research_20261129/reconstructed_output
```

빈 출력 폴더를 사용합니다. **164개 WAV가 원래 기준 출력과 바이트 단위로 모두 일치**해야 합니다. 검증 기록은 [verification/reconstruction.json](verification/reconstruction.json)에 있습니다. 이 도구를 히든 테스트 추론용으로 사용하면 안 됩니다.

직접 받은 Validation 데이터로 다시 채점하려면 모든 출력을 저장한 다음 아래 명령을 사용합니다. Clean은 이 별도 수치 채점 프로세스에서만 읽습니다.

```powershell
python -m pip install -r challenge2/requirements-evaluation.txt
python challenge2/research_20261129/evaluate.py --dataset "D:/dataset" --output challenge2/research_20261129/reconstructed_output
```

## 연구 코드와 학습 가중치

주요 단계는 Noisy 기반 잡음 추정·전처리, 공개 신경망 복원, 크기와 위상의 독립 결합, Train Noisy만 사용한 추가 학습입니다. 마지막 라운드에서는 시간 격자 평균, BLINC 계열 보정, 다중 프레임 통계 필터, 의미 특징 기반 학습, 마스킹한 Noisy 스펙트럼 자기지도 학습, 공개 브리지 모델과 제한된 결합을 비교했습니다.

- 기준 마지막 결합: `r4_decoupled_fusion.py`, `combine_routes_r11.py`, `finish_joint_r11.py`
- 기준 자체 학습: `prepare_r11.py`, `train_r11.py`, `audit_r11.py`, `infer_r11.py`
- 의미 특징 추가 학습: `train_ssl_r13.py`, `audit_ssl_r13.py`
- Noisy 마스킹 추가 학습: `train_blindspot_r14.py`, `audit_blindspot_r14.py`
- 고정된 Noisy 기반 잡음 분기와 통계 전처리: `probe_bank_r9.py`, `consensus_input_r9.py`, `robust_common_input_r11.py`

선택된 R7/R8/R10/R11/R13/R14 학습 체크포인트와 공개 GAP 기본 Predictor를 **Git LFS**로 보존합니다. 선택되지 않은 학습 중간 체크포인트는 포함하지 않습니다. 모델 구조·원리·외부 출처는 해당 스크립트, `training_manifest.json`, `external/**/source.json`, `external/checkpoints/**/source.json` 및 [외부 자료 안내](THIRD_PARTY_NOTICES.md)를 확인합니다.

연구 스크립트의 개인 PC Python 실행 경로는 현재 인터프리터로 치환했고, 치환 전후 해시는 `source_inventory.json`에 기록했습니다. 기록 JSON의 로컬 경로는 `${RESEARCH_ROOT}`, `${DATASET_ROOT}`, `${WORKSPACE_ROOT}`로 표기했습니다. `DATA_POLICY.json`의 데이터 위치 기본값은 저장소 루트의 `dataset/`입니다. 전체 연구를 다시 수행하려면 데이터 경로·연구 의존성·필요한 외부 모델과 Noisy 유래 학습 캐시를 준비해야 합니다. 일부 스크립트는 XPU 및 고정 164개 Validation 조건을 가정합니다. 이 폴더를 완성된 범용 추론 패키지로 간주하지 않습니다.

원래 연구 스크립트는 이 폴더를 작업 디렉터리로 사용합니다. 환경을 준비한 후 `cd challenge2/research_20261129`에서 실행하며, 다른 데이터 위치를 사용하면 `DATA_POLICY.json`의 `dataset_root`를 직접 수정합니다. 메타데이터의 `${...}` 표기는 경로 기록용이며, 포함하지 않은 캐시는 해당 생성 단계부터 다시 만들어야 합니다.

## 데이터 사용과 한계

- 제공 Train/Validation Clean은 출력 저장을 마친 뒤 **PESQ/SNR 등 수치 채점에만** 사용했습니다. 학습 정답·교사 특징·손실·잡음 추출·추론·출력 보정으로 사용하지 않았습니다.
- 제공 과제의 답안 코드는 분석하거나 복사하지 않았습니다. `external/`은 별도로 확인한 공개 구현입니다.
- 추가 학습에는 기존 Train Noisy와 그로부터 얻은 추정 자료를 사용했고, 새 음성을 만들거나 외부 음성 코퍼스를 추가하지 않았습니다.
- 파일별 정답 점수를 이용하는 추론 분기나 정답 기반 음량·시간 정렬을 사용하지 않았습니다.
- 추가 학습에서 일부 잡음 범주와 화자를 제외했지만, 공개 모델의 사전학습이나 잡음 추정 은행까지 완전히 배제한 실험은 아닙니다. 따라서 히든 테스트의 새로운 잡음 전체에서 개선됐다고 결론 내리지 않습니다.
- 저장소의 이전 CNN 자료는 별도 역사 자료로 남아 있으며, 이 Noisy-only 연구의 코드·학습·점수와 구분합니다.

AI 활용 내역서와 최종 보고서는 이번 업로드에서 새로 작성하지 않았습니다.
