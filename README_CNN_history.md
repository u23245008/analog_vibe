# analog_vibe

신호 및 시스템 2조 (상하이 조) 2차 과제

배포된 3층 CNN으로 첫 실험을 진행합니다. 모델은 noisy 음성의 STFT에서 감쇠 마스크를 예측하고 입력 위상을 사용해 파형을 복원합니다.

## 첫 실험 결과

2026년 11월 22일, RTX 5060 Laptop GPU에서 학습 1,296쌍으로 새 모델을 학습하고 검증 164개 전체를 평가했습니다.

| 비교 대상 | 평균 PESQ-WB | 평균 SNR (dB) |
| --- | ---: | ---: |
| 잡음 입력 | 1.394672 | 9.634146 |
| 배포 가중치 재평가 | 1.692185 | 13.060402 |
| 새 학습 가중치, float 출력 | 1.681403 | 13.117612 |
| 새 학습 가중치, CPU 제출 실행 후 저장 WAV | 1.681437 | 13.117603 |

새 학습은 79 epoch에서 조기 종료됐으며 66 epoch의 가중치가 선택됐습니다. 배포 가중치보다 평균 PESQ가 약 0.0107 낮아, 이후 모델 개선의 비교 기준으로 보관합니다. 기본 추론 가중치 `checkpoints/mask_cnn.pt`는 이번에 새로 학습한 모델입니다.

데이터 로딩을 마친 뒤 배포 가중치 평가부터 새 학습과 최종 평가까지 약 153초가 걸렸습니다. GPU 학습과 CPU 추론은 부동소수점 연산에 따라 작은 수치 차이가 있습니다.

파일별 점수와 학습 기록은 `runs/001_baseline/`, 제출 실행 후 저장 WAV의 별도 평가 결과는 `runs/001_baseline/submission_evaluation/`에 있습니다.

## 실행 환경

Python 3.12와 PyTorch 2.11.0을 사용합니다.

GPU 환경은 PyTorch 공식 CUDA 12.8 빌드로 준비했습니다.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

CPU에서 실행할 때는 PyTorch 설치 명령의 인덱스를 https://download.pytorch.org/whl/cpu 로 바꿉니다.

## 추론

```powershell
.venv\Scripts\python.exe main.py --input input --output output
```

기본 가중치는 `checkpoints/mask_cnn.pt`입니다. CPU에서 오프라인으로 실행되며, GPU를 사용하려면 `--device cuda`를 추가합니다.

입력은 챌린지 형식인 16 kHz 모노 WAV입니다. 모든 입력 WAV를 처리해 `output/` 바로 아래에 같은 파일명과 표본 수의 16-bit PCM WAV를 저장합니다. 입력은 하위 폴더까지 찾으며 파일명은 서로 달라야 합니다.

## 첫 실험 재현

배포 폴더를 준비한 다음 실제 위치를 `--data-root`에 지정합니다.

```powershell
.venv\Scripts\python.exe experiment.py --data-root "D:/datasets/deep_learning_noise_reduction_challenge" --device cuda --output runs/001_baseline
```

배포 가중치를 검증 164개에서 먼저 평가한 뒤, 학습 1,296쌍으로 무작위 초기화한 새 모델을 학습합니다. 학습과 검증의 화자가 겹치지 않는지 확인합니다.

기본 설정은 seed 42, batch size 16, Adam 학습률 0.001, STFT 512/hop 128, CNN 채널 64/64, 커널 5/3/1입니다. 손실은 복원 스펙트럼과 clean 스펙트럼의 log-magnitude L1입니다.

최대 200 epoch 동안 학습하고, 검증 164개 평균 PESQ-WB가 가장 높은 가중치를 선택합니다. 최소 30 epoch 이후 0.001 이상의 개선이 20 epoch 동안 없으면 종료합니다. 학습률은 검증 PESQ가 정체되면 절반으로 낮춥니다.

학습 기록, 파일별 점수, 배포본 재현 결과와 요약은 `runs/001_baseline/`에 저장합니다. float 출력과 실제 PCM-16 저장 출력을 모두 평가합니다. 기존 실험 폴더를 보존하려면 새 실험에서 다른 `--output` 경로를 지정합니다.

## 저장 WAV 평가

```powershell
.venv\Scripts\python.exe main.py --input "D:/datasets/deep_learning_noise_reduction_challenge/validation/noisy" --output output
.venv\Scripts\python.exe evaluate.py --data-root "D:/datasets/deep_learning_noise_reduction_challenge" --output output
```

PESQ-WB는 16 kHz에서 파일별로 계산한 뒤 산술평균합니다. SNR은 clean과 처리 파형의 제곱오차로 계산합니다. 두 지표 모두 전체 길이의 원래 clean과 저장된 처리 파형을 그대로 비교합니다.

검증 결과는 공개된 Validation의 결과이며, 최종 순위는 조교가 평가하는 비공개 테스트셋에서 결정됩니다.
