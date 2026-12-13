# 신호 및 시스템 2차 챌린지 · GAP + HF + ZipEnhancer

잡음이 섞인 16 kHz 모노 3초 WAV를 복원하는 제출본입니다. 새 입력은 `input/`에서 읽고 파일명과 형식을 유지해 `output/` 바로 아래에 PCM 16비트 WAV로 저장합니다. 추론은 로컬에서 실행됩니다.

## 설치와 실행

Python **3.12.10**과 Git LFS가 필요합니다. CUDA 환경은 PyTorch **2.11.0+cu128**에서 검증했습니다. `requirements.txt`에 추론 패키지 버전을 기록했습니다.

```bash
git lfs install
git lfs pull
python -m venv .venv
```

Windows에서는 `.venv\Scripts\Activate.ps1`, Linux/macOS에서는 `source .venv/bin/activate`로 가상 환경을 활성화합니다. CUDA 12.8 빌드를 사용할 때는 아래 첫 명령으로 PyTorch를 먼저 설치합니다. CPU 환경은 `requirements.txt`에 적힌 PyTorch를 사용합니다.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python main.py --verify-assets
python main.py
```

기본 실행은 CUDA가 있으면 배치 크기 2로 처리합니다. 출력 경로에는 빈 디렉터리를 사용하세요. 경로와 실행 장치를 지정할 수 있습니다.

```bash
python main.py --input input --output output --device cpu
```

## 모델과 설정

GAP-URGENet의 TF-GridNet 계열 Predictor와 공개 ZipEnhancer가 각각 복원 음성을 만듭니다. HF 채널 왜곡으로 판정된 입력에는 MP-SENet 기반 보정을 적용합니다. 두 복원 신호의 위상이 일치하는 시간·주파수 구간에서 크기를 결합하고, 마지막에 음량을 유지하면서 주파수 대비를 조정합니다. 모델 설정, 가중치 경로, SHA-256은 `models/manifest.json`에 있습니다. 모든 추론 가중치는 브랜치의 Git LFS에 포함됩니다.

제출 Predictor는 `extended_speech48`에서 시작해 240회 추가 학습한 뒤, 음성 재구성 블록에 생긴 업데이트를 반영한 가중치입니다. 공개 음성 하나에 서로 다른 잡음을 섞어 두 입력을 만들었습니다. 잡음이 약한 입력에 대한 기존 모델의 복원을 참고해, 잡음이 강한 입력에서도 겹치는 말소리와 광대역 잡음에 묻힌 음성 성분을 보존하도록 학습했습니다. 기존 잡음 유형은 과제 Train Noisy에 대한 기존 모델의 추정치와 공개 혼합 데이터로 함께 학습했습니다. 과제 Validation Clean은 복원 출력을 만든 뒤 채점에만 사용했습니다.

외부 학습 음성은 FLEURS Train의 12개 언어, EARS Train 화자 일부, VoiceBank-DEMAND Train을 사용했습니다. 학습 잡음은 ESC-50의 1–3번 폴드, DEMAND 환경 녹음, FSD50K 현장 녹음에서 뽑았습니다. 독립 검증 54개는 FLEURS Test 음성에 평가용으로 분리한 ESC-50 녹음과 합성 잡음을 섞은 팀 평가 세트입니다. 공개 모델 버전과 적용 범위는 외부 자료 안내에서 확인할 수 있습니다. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [FSD50K](https://zenodo.org/records/4060432)

이번 버전은 재구성 블록의 부분 업데이트와 주파수 대비 강도 `0.78`을 적용했습니다. 이전 제출본 `2a829c8`과 같은 평가에서 과제 Validation 평균은 `3.5990`, 외부 잡음 54개 평균은 `3.0722`였습니다.

## 제출 버전 검증 결과

| 평가 세트 | 파일 수 | 평균 PESQ-WB | 평균 SNR |
| --- | ---: | ---: | ---: |
| 과제 Validation | 164 | 3.6050 | 11.93 dB |
| 별도 외부 잡음 | 54 | 3.0970 | 9.22 dB |
| 파일별 동일 가중치로 합산 | 218 | 3.4791 | 11.26 dB |

RTX 5060 Laptop GPU, CUDA 배치 크기 2에서 제출 실행기의 WAV 처리는 과제 164개 **100.4초**, 외부 잡음 54개 **33.6초**였습니다. `validation.json`에 점수와 채점까지 걸린 시간이 있습니다.
