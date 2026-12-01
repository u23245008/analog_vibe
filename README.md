# analog_vibe — 2차 음성 잡음 제거

팀: **2조 상하이조** · 실행 버전 태그: **`runner-3.8005-20261202`**. 제출 회차와 AI 활용 내역서는 실제 제출 시 별도로 확정합니다.

`main.py`는 **3.8005 연구 후보(`r99_native_ceiling150`)의 처리 방식**을 새 Noisy 입력에 적용하는 실행기입니다. 기존 3.69 실행기와 연구 기록도 별도로 보존합니다.

새 `main.py`로 Validation Noisy 164개를 처음부터 처리하고 독립 채점한 평균은 **PESQ-WB 3.800427 / SNR 21.163986 dB**입니다. 원래 연구 산출물은 PESQ-WB 3.800461 / SNR 21.164128 dB였으며, 두 측정을 구분해 [검증 기록](challenge2/results/runner38005_validation/README.md)에 보존합니다. 이 수치는 히든 테스트 점수가 아닙니다.

## 설치와 실행

Python 3.13에서 개발·검증합니다. 저장소 루트에서 실행하세요. 최초 설치·Git LFS 다운로드가 끝나면 추론 중 추가 다운로드는 하지 않습니다.

```powershell
git lfs install
git lfs pull
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py --input input --output output
```

Linux에서는 가상환경의 Python 경로를 `.venv/bin/python`으로 바꿉니다. 실행 전 `input/` 폴더에 처리할 Noisy WAV를 넣으세요.

Windows에서는 `run_38005.cmd`를 실행해도 됩니다. CUDA/XPU 사용 시 해당 장치용 PyTorch와 TorchAudio를 먼저 설치하고 나머지 requirements를 설치합니다. `--device cpu`, `--device cuda`, `--device xpu`로 장치를 지정할 수 있으며 기본은 자동 선택입니다.

전체 Validation 수치 검증 장치는 Intel Arc 140V XPU입니다. CPU는 별도의 빈 환경에서 실제 Noisy 한 파일의 전체 처리까지 확인했습니다. CUDA 전체 처리 및 CPU의 전체 164개 수치 재현은 아직 측정하지 않았습니다. BF16을 지원하지 않는 CUDA에서는 FP32로 처리합니다.

- 입력 폴더의 WAV마다 같은 이름의 결과 WAV를 생성합니다. 과제의 16 kHz 모노·3초 입력은 출력도 48,000샘플입니다.
- 일반 길이의 파일은 3초 단위로 처리합니다. 출력의 샘플링 주파수·샘플 수·채널 수를 유지합니다. 다채널은 평균 모노로 처리 후 채널 수를 복원합니다.
- 입력을 덮어쓰지 않습니다. 기존 결과 교체에는 `--overwrite`가 필요하며 관련 없는 WAV가 들어 있는 출력 폴더는 사용하지 않습니다.
- 여러 신경망과 참조 잡음 분석을 순차 실행하는 오프라인 방식이라 실행 시간이 깁니다. 모든 중간 파일은 `challenge2/.runtime38005/jobs/`에 보관합니다.
- 이번 전체 164개 추론은 Intel Arc 140V XPU에서 약 **4시간 39분** 걸렸습니다. CPU 한 파일은 약 15분이었고, 다른 장치·파일 수·배치에 따른 시간은 달라집니다. 작업 폴더에는 중간 WAV가 다수 생성되므로 여유 저장 공간이 필요합니다.
- 중단한 작업을 계속하려면 같은 입력으로 `--work-dir 작업폴더 --resume`을 지정합니다. 코드·가중치가 바뀌면 새 작업 폴더를 사용합니다.

## 처리 방식과 데이터 제한

공개 신경망 및 Train Noisy만으로 추가학습한 모델, 고정 Train Noisy 참조 자료, 입력에서 재계산하는 잡음 상관도와 보수적 스펙트럼·위상 결합을 사용합니다. 고정된 하나의 규칙을 사용하며 추론 중 PESQ/SNR로 파일별 처리 방식을 선택하지 않습니다.

제공 **Clean은 출력 생성 완료 후 분리된 수치 채점에만 사용**합니다. 추론·교사·추가학습·음량이나 시간 보정에는 사용하지 않습니다. 과제 답안 코드를 참고하지 않았으며 새로운 음성을 합성하지 않았습니다. 원래 Validation 처리 WAV와 과거 파일별 분기 목록을 새 입력 추론에 재사용하지 않습니다.

참조 ZIP에는 Train Noisy 원본과 그 모델 추정 잡음·음성만 포함합니다. 제공 Clean과 Validation 원본/처리본은 포함하지 않습니다. 학습된 가중치·모델 설정·참조 ZIP은 저장소에 포함하며 Git LFS로 내려받습니다. 런타임은 파일 해시를 검사합니다.

원래 세그먼트 이름의 인접 파일이 함께 있으면 음성 문맥으로 사용하고, 인접 파일이 없으면 입력 자체를 반사 패딩합니다. 같은 배치에서 공통 잡음을 추정하는 단계도 있어 입력 파일의 조합에 따라 결과가 달라질 수 있습니다. 알려지지 않은 잡음에서는 참조 일치 신뢰도가 부족하면 신경망 추정으로 되돌아갑니다. 모든 파일의 완벽한 잡음 제거와 음성 보존을 보장하지 않습니다.

## 검증과 자료

```powershell
.venv\Scripts\python.exe -m unittest challenge2.test_runner38005 -v
```

- `challenge2/runner38005/`: 새 입력용 실행 파이프라인과 오프라인 자산 검사
- `challenge2/assets38005/manifest.json`: 실행 자산 SHA-256
- `challenge2/artifacts/runner38005_bank.json`: Train Noisy 참조 ZIP 정보
- [3.8005 원본 연구 기록](challenge2/research_20261201/README.md): 실험 비교와 고정 연구 출력
- [이전 연구 기록](challenge2/research_20261129/README.md): 3.6900 단계까지의 연구 이력
- [교체 전 3.69 실행기 보존 태그](https://github.com/u23245008/analog_vibe/tree/archive/main-with-runner-3.69-20261202): 이전 실행기·참조 자료까지 다시 실행할 때 사용합니다. 과거 점수와 실험 기록은 현재 저장소에서도 보존합니다.
- 현재 저장소의 3.69 실행기는 `python challenge2/denoise_369.py` 또는 `run_369.cmd`로 별도 실행합니다. 기본 `main.py`와 `run_38005.cmd`는 3.8005 처리 방식을 사용합니다.
- [외부 구현·모델 출처](challenge2/THIRD_PARTY_NOTICES.md)

최종 보고서와 이번 제출용 AI 활용 내역서는 아직 작성하지 않았습니다.
