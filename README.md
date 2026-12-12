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

제출 Predictor는 통신 채널 조건을 추가한 360회 미세조정의 240번째 체크포인트입니다. AdamW, 초기 학습률 `1.35e-5`, 코사인 감쇠를 사용했습니다. 기존 모델의 과제 Train Noisy 추정치와 공개 음성·잡음으로 생성한 혼합 데이터를 사용했습니다. 채널 대역 제한, 페이딩, 과부하와 배경 잡음을 공개 음성에 적용했습니다. 과제 Clean은 복원 출력이 생성된 뒤 검증 채점에만 사용했습니다. 독립 개발용 비교에서 체크포인트를 고른 뒤, 과제 Validation과 별도 외부 잡음 세트를 평가했습니다.

외부 학습 음성은 FLEURS Train, EARS Train 화자 일부, VoiceBank-DEMAND Train을 사용했습니다. 학습 잡음은 ESC-50의 1–3번 폴드와 DEMAND·FSD·기기 잡음의 학습 분할에서 뽑았습니다. 별도 EARS 검증에는 학습에 쓰지 않은 화자를 사용했습니다. 공개 모델 버전과 적용 범위는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리했습니다.

## 제출 버전 검증 결과

| 평가 세트 | 파일 수 | 평균 PESQ-WB | 평균 SNR |
| --- | ---: | ---: | ---: |
| 과제 Validation | 164 | 3.5990 | 14.08 dB |
| 별도 외부 잡음 | 54 | 3.0722 | 10.49 dB |
| 파일별 동일 가중치로 합산 | 218 | 3.4685 | 13.19 dB |

CUDA 배치 크기 2의 단독 검증은 과제 164개 **111.0초**, 합산 218개 **148.7초**였습니다. `validation.json`에 소수점 이하 전체 수치가 있습니다. 외부 잡음 54개는 팀의 별도 평가 세트입니다.
