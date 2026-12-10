# 2조 상하이조 평가용 스냅샷

평가 브랜치 `challenge2/evaluation-20261210`의 루트 `main.py`는 공개 `main`의 통합 실행본 `r185_step08192_native_general_s25`입니다. [설치·실행 안내](../../README.md)와 [기존 검증 기록](../results/selected38365/verification.json)을 참고하세요. 제출 버전은 아래 브랜치를 받은 후 `git rev-parse HEAD`로 확인할 수 있습니다.

```powershell
git lfs install
git -c core.longpaths=true clone --depth 1 --branch challenge2/evaluation-20261210 --single-branch https://github.com/u23245008/analog_vibe.git
cd analog_vibe
git lfs pull
git rev-parse HEAD
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py --input input --output output
```

Linux에서는 Python 경로를 `.venv/bin/python`으로 사용합니다. 추론 가중치와 설정은 저장소에 포함되어 있습니다. 초기 설치와 Git LFS 다운로드를 마친 뒤에는 인터넷 연결 없이 추론할 수 있습니다. 평가 입력은 16 kHz 모노, 48,000샘플 WAV입니다. 출력은 `output/` 바로 아래에 입력과 같은 이름으로 생성합니다.

## 결과와 실행 범위

| 기록 | PESQ-WB | SNR (dB) | 측정 범위 |
|---|---:|---:|---|
| 통합 실행본의 선택 연구 결과 | 3.83654651 | 22.24948261 | 제공 Validation 164개. 기존 연구 전체 결과와 통합 실행본의 Noisy부터 시작한 1개 파일 검증은 [별도 기록](../results/selected38365/verification.json) 참조 |
| 비교용 고정 Validation 기준 | 3.80631400 | 18.73931291 | `wide_medium` 출력 164개 |
| 고정 Validation 보정 비교 중 최고 | 3.80695040 | 18.20986912 | `joint_reverse` 출력 164개 |
| 실제 HF만 선택 보정한 고정 Validation 실험 | 3.80631400 | 18.73931291 | HF 감지 0/164. 기준 WAV와 바이트 단위로 일치 |
| 독립 GAP + HF 실행본의 새 추론 | 3.53184715 | 21.81953723 | 제공 Validation 164개. 출력과 입력의 파일명·형식 대조 완료 |

고정 기준의 점수는 해당 시점에 복원한 164개 WAV의 연구 기록입니다. 아래 HF 실행 명령은 임의 Noisy를 새로 처리하기 위해 GAP Predictor를 앞단으로 사용합니다. 이 실행 자체의 Validation 점수는 [새 추론 평가](results/fresh_hf_runner_validation.json)에 기록했습니다. 비공개 히든 테스트 483개의 점수는 측정하지 않았습니다.

## 실제 HF 선택 보정 재현

다음 독립 실행본은 3초 Noisy를 GAP Predictor로 복원하고, 입력에서 실제 HF 수신 특성을 감지한 경우에만 MP-SENet HF 전용 보정을 적용합니다. 동일한 Noisy에 `--mode gap`을 사용하면 보정 전 대조군을 생성합니다. 두 모드는 서로 다른 비어 있는 출력 폴더를 사용합니다.

```powershell
.venv\Scripts\python.exe challenge2/hf_evaluation/denoise.py --verify-assets
.venv\Scripts\python.exe challenge2/hf_evaluation/denoise.py --input input --output output_hf --device cuda
.venv\Scripts\python.exe challenge2/hf_evaluation/denoise.py --input input --output output_gap --device cuda --mode gap
```

CUDA가 없는 환경에서는 `--device cpu`를 사용합니다. 의존성은 저장소 루트 `requirements.txt`로 설치합니다. 독립 실행본의 새 Validation 수치는 Python 3.14.7, PyTorch 2.14.1+cu130과 RTX 5060 Laptop GPU에서 측정했습니다. HF 미세조정에서 변경된 디코더 텐서 57개를 분할 파일로 제공하며, 실행 전에 해시를 검사하고 동결된 공개 모델 가중치 위에 불러옵니다. 전체 HF 체크포인트와 재구성한 모델의 텐서가 일치함을 확인했습니다. [모델 파일과 해시](../hf_evaluation/model_manifest.json)

추론을 마친 후 별도 채점 환경에서 다음 명령으로 제공 Validation을 채점할 수 있습니다.

```powershell
.venv\Scripts\python.exe -m pip install -r challenge2/requirements-evaluation.txt
.venv\Scripts\python.exe challenge2/evaluate.py --dataset DATASET --output output_hf
```

직전 실험에서는 별도 수신 세션의 실제 HF 28개를 모두 감지했습니다. 앞단 대비 PESQ-WB가 1.94883에서 1.95843으로, SNR이 −4.25711에서 −4.25270 dB로 변했습니다. HF 모사, 광대역, 날씨 및 기타 외부 평가 입력 82개에는 엄격한 기준에서 보정을 적용하지 않았습니다. 수신 28개는 한 세션의 송신 5건을 포함합니다. 같은 28개를 독립 실행본으로 다시 처리했을 때도 모두 감지했고 PESQ-WB 1.95842, SNR −4.25270 dB였습니다. [실제 HF 재실행 기록](results/fresh_hf_runner_received.json)

## 학습 및 출처

- **GAP Predictor**는 공개 GAP-URGENet의 TFGridNet Predictor에 과제 Train Noisy 추정 자료를 사용한 192 업데이트 EMA 학생입니다. 배포 체크포인트는 `runtime_sources/noisy_adaptation_r11/checkpoints/ema_step0192.pt`에 있습니다. [공개 구현](https://github.com/Xiaobin-Rong/gap-urgenet) · [공개 초기 가중치](https://huggingface.co/Xiaobin-Rong/gap-urgenet)
- **MP-SENet HF 보정**은 공개 DNS 체크포인트에서 마스크와 위상 디코더를 240스텝 미세조정했습니다. 배치 크기는 3이고 AdamW 학습률은 `3e-5`입니다. 동결 교사가 Noisy에서 만든 추정 음성을 목표로 사용했습니다. 외부 HF 음성 29개를 120슬롯에 사용했습니다. 비교한 천둥·폭우 전용 모델은 현장 음성 16개를 120슬롯에 사용했습니다. 추론 시 보정 강도는 `0.3125`입니다. [MP-SENet 구현](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792) · [학습 설정](results/hf_only_training.json)
- **HF 감지기**는 입력 STFT의 대역별 에너지, 분위수, 시간 변화를 쓰는 두 분류기로 구성했습니다. 모델별 480스텝으로 학습했습니다. Paderborn Dev 송신 176–180을 감지기 학습, 186–190을 임계값 설정과 HF 디코더 학습, 181–185를 평가에 사용했습니다. 과제 Train Noisy와 그 HF 모사를 음성 대조 자료로 사용했습니다. [감지기 설정·분할](results/hf_calibration.json) · [Paderborn HF 코퍼스 v2.1, CC BY 4.0](https://zenodo.org/records/6557021)
- **날씨 실험**에는 CC0 또는 CC BY 4.0으로 공개된 Freesound 현장 녹음의 공개 MP3를 사용했습니다. 발화 구간을 선별한 뒤 원본 세션 단위로 분리했습니다. ESC-50 날씨 잡음의 폴드 1–4는 기존 증강에 사용했고 폴드 5 별도 소스는 환경 평가용으로 사용했습니다. 실제 날씨 녹음의 DNSMOS와 짝지은 합성 입력의 PESQ·SNR을 구분했습니다. [날씨 녹음과 라이선스](results/weather_sources.json) · [ESC-50 데이터](https://doi.org/10.7910/DVN/YDEPUT)

이 스냅샷의 추가 학습에는 SD와 과제 Clean을 사용하지 않았습니다. 과제 Clean은 출력 완료 후 분리된 수치 채점에만 사용했습니다. [수치 비교 CSV](results/)와 [AI 활용 내역 초안](AI_USAGE_DRAFT.md)을 제공합니다.

[새 체크아웃의 HF·일반 음성 추론 검사](results/fresh_checkout_gpu_smoke.json)에서 HF 입력과 일반 입력의 파일명·형식 및 보정 분기를 확인할 수 있습니다.
