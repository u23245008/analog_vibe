# analog_vibe — 3.8005 음성 잡음 제거 실행본

팀: **2조 상하이조**. 이 main에는 선택한 **3.8005 처리 방식의 실행 코드, 가중치·필수 참조 자료, 실행 안내, Validation 평가 결과**만 포함합니다.

## 설치 및 실행

Python **3.13**에서 검증했습니다. Git LFS를 설치한 뒤 저장소 루트에서 실행합니다.

```powershell
git clone --depth 1 https://github.com/u23245008/analog_vibe.git
cd analog_vibe
git lfs install
git lfs pull
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py --input input --output output
```

Linux에서는 `.venv/bin/python`을 사용합니다. Windows에서는 설치 후 `run_38005.cmd`로도 실행할 수 있습니다. CUDA/XPU는 해당 장치용 PyTorch와 TorchAudio를 먼저 설치하세요. `--device cpu`, `--device cuda`, `--device xpu`를 지정할 수 있고, 기본은 자동 선택입니다.

`input/`에 Noisy WAV를 넣으면 `output/` 바로 아래에 **같은 파일명의 WAV 하나씩** 저장합니다. 과제의 16 kHz 모노 48,000샘플 입력은 같은 형식을 유지합니다. 일반 길이·샘플링 주파수도 원래 길이와 샘플링 주파수로 돌려주며, 다채널은 모노로 처리한 뒤 채널 수를 복원합니다. 입력과 출력 경로는 분리하세요. 기존 결과를 교체할 때는 `--overwrite`가 필요합니다.

모델 가중치·설정과 고정 Train Noisy 참조 ZIP을 포함하므로, 설치와 Git LFS 다운로드가 끝나면 **추론 중 추가 다운로드가 없습니다**. 참조 ZIP은 Clean이 아닌 Train Noisy와 그 모델 추정 성분이며 실행에 필요합니다. 파일 크기가 작고 `version https://git-lfs...`로 시작한다면 가중치 대신 포인터만 받은 것이므로 `git lfs pull`을 실행하세요.

## Validation 평가 결과

| 측정 | 파일 수 | 평균 PESQ-WB | 평균 SNR (dB) |
|---|---:|---:|---:|
| 원래 3.8005 연구 산출물 | 164 | 3.800461356 | 21.164128159 |
| main.py로 처음부터 생성한 결과 | 164 | **3.800427133** | **21.163985522** |

모든 파일에 동일한 가중치를 적용했고 제외 파일은 없습니다. [평가 결과 및 검증 범위](challenge2/results/runner38005_validation/README.md), [파일별 점수](challenge2/results/runner38005_validation/per_file_scores.csv)를 확인하세요. **공개 Validation 수치이며 히든 테스트 점수가 아닙니다.**

전체 164개는 Intel Arc 140V XPU에서 약 **4시간 39분** 걸렸습니다. CPU는 별도 설치 환경에서 한 파일 전체 처리에 약 15분 걸렸습니다. CPU/CUDA의 전체 164개 점수 재현은 아직 측정하지 않았습니다. 여러 모델을 순차 실행하므로 충분한 시간과 중간 파일 저장 공간이 필요합니다. 중간 작업은 `challenge2/.runtime38005/`에 저장합니다. 같은 입력으로 `--work-dir 작업폴더 --resume`을 사용하면 이어서 실행할 수 있습니다. 코드·환경이 달라지면 새 작업 폴더를 사용하세요.

## 실행 구성

- `main.py`, `run_38005.cmd`: 실행 진입점
- `challenge2/runner38005/`, `challenge2/denoise_38005.py`: 고정된 3.8005 처리 과정과 입출력 검사
- `challenge2/runtime_sources/`: 해당 처리에 필요한 단계 코드·모델 구현·선택 가중치와 설정
- `challenge2/assets38005/`: 추가 가중치·의존 코드 및 실행 자산 SHA-256 목록
- `challenge2/artifacts/runner38005_bank.zip`: 고정 Train Noisy 참조 자료 (Git LFS)
- `challenge2/results/runner38005_validation/`: 해당 버전의 수치와 실행 검증 기록
- `challenge2/THIRD_PARTY_NOTICES.md`, `challenge2/licenses38005/`: 외부 코드·가중치의 출처와 라이선스

공개 딥러닝 모델, Train Noisy만으로 추가 학습한 모델, 잡음 참조 검색과 스펙트럼·위상 결합을 사용합니다. **과제 Clean은 모든 출력이 생성된 후 별도 수치 채점에만 사용**하며 추론·학습·음량/시간 보정에 사용하지 않습니다. 추론에서 과거 Validation 출력이나 파일별 정답 점수로 분기를 선택하지 않습니다. 과제 답안 코드는 참고하지 않았습니다.

인접한 원래 세그먼트 파일들이 함께 있으면 문맥으로 사용하고, 없으면 입력 자체를 반사 패딩합니다. 현재 입력 묶음에서 공통 잡음을 추정하기도 하므로 파일명·입력 묶음이 달라지면 결과도 달라질 수 있습니다. 알려지지 않은 잡음의 참조 신뢰도가 낮으면 신경망 추정으로 되돌아갑니다. 모든 파일의 완벽한 잡음 제거와 음성 보존을 보장하지 않습니다.

## 검증 및 별도 채점

```powershell
.venv\Scripts\python.exe -m unittest challenge2.test_runner38005 -v
```

제공 Validation을 채점하려면 먼저 Noisy 전체를 처리한 뒤, 별도 평가 환경에 `challenge2/requirements-evaluation.txt`를 설치하고 실행합니다. `DATASET`은 제공 데이터의 루트이며 Clean은 이 채점 단계에서만 읽습니다.

```powershell
python -m pip install -r challenge2/requirements-evaluation.txt
python challenge2/evaluate.py --dataset DATASET --output output
```

기존 실험 자료는 [보존 브랜치](https://github.com/u23245008/analog_vibe/tree/archive/research-before-38005-only-20261202)에 남겨 두었습니다. 최신 main에는 연구 과정 전체와 3.69 실행기를 포함하지 않습니다. 최종 보고서·이번 제출용 AI 활용 내역서는 별도로 준비해야 합니다.
