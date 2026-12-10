# analog_vibe — 선택 모델 3.8365

**[2026-12-10 평가 브랜치와 실험 검증 자료](challenge2/evaluation_20261210/README.md)**

**2조 상하이조 / 2차 음성 잡음 제거 챌린지**

이 main은 **`r185_step08192_native_general_s25` 하나의 실행본**입니다. 해당 경로에 필요한 추론 코드·가중치·Noisy 참조 자산·설치 안내·평가 결과만 포함합니다. 다른 후보의 학습 프로그램, 실험 결과, 외부 학습 데이터, 과제 Clean WAV는 포함하지 않습니다.

## 설치와 실행

Python **3.13**, PyTorch **2.11.0** 계열에서 검증합니다. Git LFS를 먼저 설치하세요.

```powershell
git clone --depth 1 https://github.com/u23245008/analog_vibe.git
cd analog_vibe
git lfs install
git lfs pull
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py --input input --output output
```

Linux에서는 `.venv/bin/python`을 사용합니다. Windows에서는 설치 후 `run.cmd`로도 실행할 수 있습니다. CUDA/XPU는 해당 장치용 PyTorch와 TorchAudio를 먼저 설치하세요. `--device cpu`, `--device cuda`, `--device xpu`를 지원하며 기본은 자동 선택입니다. 수치 검증 장치는 Intel Arc 140V XPU이고 CPU/CUDA 전체 Validation 점수의 동일성은 아직 측정하지 않았습니다.

`input/`의 Noisy WAV마다 `output/` **바로 아래에 같은 파일명의 WAV 하나씩** 저장합니다. 16 kHz 모노 3초 입력은 **48,000샘플**을 유지합니다. 다른 샘플링 주파수·길이·채널 수도 복원합니다. 다채널은 모노 처리 후 채널 수를 복원합니다. 입력과 출력 폴더를 분리하세요. 기존 결과 교체에는 `--overwrite`가 필요합니다.

가중치·설정과 고정 Train Noisy 참조 ZIP이 포함되어 **추론 중 추가 다운로드가 필요 없습니다**. 작은 LFS 포인터만 받았다면 `git lfs pull`을 실행하세요. 자산 SHA-256은 실행 전에 검사합니다.

## 평가 결과와 검증 범위

| 평가 대상 | 파일 수 | 평균 PESQ-WB | 평균 SNR (dB) |
|---|---:|---:|---:|
| 선택된 연구 실행 결과 | 164 | **3.8365465083** | **22.2494826145** |

파일마다 동일한 가중치를 적용했고 제외 파일은 없습니다. [평가 요약](challenge2/results/selected38365/evaluation.json), [파일별 점수](challenge2/results/selected38365/per_file_scores.json), [이식 검증](challenge2/results/selected38365/port_equivalence.json)을 제공합니다.

공개 Validation 연구 실행의 점수이며 **히든 테스트 483개 점수가 아닙니다**. 통합 실행본을 처음부터 전체 164개에 재실행한 수치와 구분합니다. 이식 검증은 기존 Noisy 기반 중간 결과를 이용한 단계 일치 검사이며, 실제 Noisy부터 새로 시작한 실행 확인은 별도입니다. [검증 범위](challenge2/results/selected38365/verification.json)를 확인하세요.

## 선택된 처리 과정

1. 공개 딥러닝 모델들의 추정과 Noisy 기반 참조 잡음 제거를 결합해 앞단 복원 결과를 생성합니다.
2. 선택한 TFGridNet 추가학습 가중치, 주변 세그먼트 문맥, 참조 위상과 작은 잔차 보정 모델을 적용합니다.
3. 고정된 전역 스펙트럼 보정 `generic_ratio25`와 추가학습 native 모델의 `ratio50` 보정을 적용합니다.
4. Noisy·앞단 복원 음성·독립 native 추정치를 입력으로 받는 **24채널 특징 기반 복소 스펙트럼 U-Net**으로 최종 보정합니다. 선택 가중치는 **8,192 업데이트**, 적용 강도는 모든 파일에서 **0.25**입니다. 잔차와 출력 레벨은 앞단 복원 음성의 RMS를 기준으로 제한합니다.

`main.py` → `challenge2/denoise_38365.py`가 진입점입니다. `runner38365/`는 선택한 추가 복원 경로이고 `assets38365/weights/`는 이 경로에 필요한 10개 학습 가중치입니다. `runner38005/`, `runtime_sources/`, `assets38005/`는 **현재 선택 모델 앞단의 필수 의존 구성**입니다. 별도 후보나 전체 실험 이력을 뜻하지 않습니다. 고정 선택 규칙과 추가 가중치 해시는 `assets38365/manifest.json`에 있습니다.

학습에는 제공 Train **Noisy에서 만든 추정 음성**과 허용된 외부 녹음 자료를 사용했습니다. 최종 보정은 외부 학습 장면 340개와 외부 개발 장면 56개를 분리했습니다. 외부 학습 정답은 허용된 외부 데이터이며 과제 Clean과 구분합니다. 과제 Clean은 **모든 출력 생성 후 별도 PESQ·SNR 수치 채점에만** 사용하며, 추론·학습·음량/시간 정렬·파일별 규칙 선택에는 쓰지 않습니다. 과제 답안 코드는 사용하지 않습니다.

고정 Train Noisy 참조 자산, 현재 입력 묶음의 공통 잡음, 이름이 인접 세그먼트임을 나타내는 경우의 문맥을 사용합니다. 참조 신뢰도가 낮거나 주변 파일이 없으면 신경망 추정과 입력 자체의 반사 패딩으로 처리합니다. 입력 묶음·파일명이 달라지면 결과도 달라질 수 있습니다. 모든 새로운 잡음에서 같은 점수나 완벽한 음성 보존을 보장하지 않습니다.

공개 코드·가중치와 라이선스는 [외부 출처](challenge2/THIRD_PARTY_NOTICES.md)에 있습니다. 추가 가중치는 공개 GAP/TFGridNet 기반 추가학습 모델과 팀에서 구현한 보정 모델이며, 공개 가중치를 전부 직접 학습한 것처럼 표시하지 않습니다.

## 실행 시간과 이어 실행

여러 모델을 순차 실행합니다. 앞단만 기존 XPU 전체 164개 실행에 약 4시간 39분이 걸렸으며 현재 경로는 추가 복원이 있어 더 오래 걸립니다. 새 통합 실행본 전체 시간은 아직 측정하지 않았습니다. 충분한 디스크 공간이 필요합니다.

```powershell
python main.py --input input --output output --device xpu --work-dir work/selected
python main.py --input input --output output --device xpu --work-dir work/selected --resume
```

기본 작업 폴더는 `challenge2/.runtime38365/`입니다. 가중치와 입력 SHA-256, 코드·환경 지문을 검사합니다. 동일 코드·환경·입력으로만 이어 실행하고 코드가 달라지면 새 작업 폴더를 쓰세요.

## 입출력 검사 및 별도 채점

```powershell
python -m unittest challenge2.test_runner38005 -v
```

먼저 Noisy 전체를 처리한 다음 평가 패키지를 설치하고 별도로 채점합니다. `DATASET`은 제공 데이터 루트입니다.

```powershell
python -m pip install -r challenge2/requirements-evaluation.txt
python challenge2/evaluate.py --dataset DATASET --output output
```

추론에는 과거 Validation 출력·정답 점수·Clean 파일이 필요하지 않습니다. 제출 시 팀명·회차·main 커밋 해시를 명시하고 해당 회차 AI 활용 내역서는 별도로 준비하세요.
