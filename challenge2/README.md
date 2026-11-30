# 2차 챌린지: 현재 선호 후보와 연구 기록

> **3.69 알고리즘의 새 입력 실행기는 루트 `main.py` 또는 `challenge2/denoise_369.py`입니다.** 164개 전체 재실측은 **PESQ 3.6891 / SNR 19.7731 dB**이며 기존보다 SNR은 0.21 dB 낮았습니다. 설치·실행·검증 결과는 [최상위 안내](../README.md)를 따릅니다. 아래 문서는 이전 3.3556 실행기의 역사 자료입니다.

현재 선택한 후보는 `pcs_25_dpdf_mix10`입니다. 제공된 Validation **164개 전체**의 저장된 PCM-16 출력으로 평가한 평균은 **PESQ-WB 3.3556065261, SNR 16.4883342516 dB**입니다. 목표 3.5는 아직 달성하지 못했습니다. 히든 테스트 점수는 확인하지 않았습니다.

이 문서의 `denoise.py`는 3.3556 실행기입니다. 최신 버전의 실행 방법은 [저장소 루트 README](../README.md)를 확인하세요. 과거 Train Clean 지도학습 CNN의 코드·가중치·실험 결과는 2026-11-30 현재 브랜치에서 제거했습니다. 현재 Noisy-only 실행기와 연구 자료는 유지합니다. 이 삭제는 과거 Git 커밋을 변경하지 않습니다.

## 설치 및 실행

Python 3.13에서 실행을 검증했습니다. 저장소 루트에서 실행합니다.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r challenge2/requirements.txt
.venv\Scripts\python.exe challenge2/denoise.py --input input --output output
```

CUDA 환경은 동일 버전의 PyTorch/TorchAudio CUDA 빌드를 설치하고 `--device cuda`, Intel XPU 환경은 해당 XPU 빌드를 설치하고 `--device xpu`를 지정합니다. 기본값은 CPU입니다. 네 모델과 극성 반전 추론을 사용하므로 CPU 실행은 오래 걸릴 수 있습니다. 가중치는 이 브랜치에 포함했으며, 기본 추론은 모델 다운로드나 인터넷 연결을 요구하지 않습니다.

입력 폴더 아래의 모든 WAV를 찾아 출력 폴더 바로 아래에 같은 파일명으로 저장합니다. 샘플링 주파수·채널 수·샘플 수를 유지하고 PCM-16으로 저장합니다. 같은 파일명의 입력이 여러 하위 폴더에 있으면 오류로 알립니다. 출력이 이미 있으면 `--overwrite`로 명시해야 덮어씁니다. 다른 샘플링 주파수는 내부적으로 16 kHz로 변환해 처리하고, 원래 주파수로 되돌립니다. 점수 실험은 16 kHz 모노 3초 파일에서 수행했습니다.

## 선택한 처리 과정

1. ZipEnhancer, MossFormerGAN-SE-16K, MP-SENet DNS 각각에 원래 극성과 반전 극성을 입력합니다.
2. 반전 결과의 극성을 되돌린 뒤 모델별로 50:50 평균합니다.
3. 세 모델의 STFT 크기를 제곱평균 방식으로 결합합니다. 가중치는 Zip 0.25, Moss 0.25, MP 0.5이며, 복소 가중평균에서 위상을 얻습니다.
4. DPDFNet-8 출력을 10% 결합합니다.
5. 세기 0.25의 완만한 PCS 계열 대비 보정을 적용하고 처리 음성의 RMS를 유지합니다.

연구에서 단계마다 WAV를 저장했던 PCM-16 양자화를 메모리 안에서 동일하게 재현합니다. 파라미터는 입력 파일명이나 정답 점수에 따라 바뀌지 않습니다. MP-SENet의 기존 체크포인트와 호환되는 원래 추론 레이아웃을 사용합니다.

## 평가

아래의 데이터 경로는 직접 받은 과제 데이터 위치로 지정합니다. 원본 데이터는 저장소에 포함하지 않았습니다.

```powershell
.venv\Scripts\python.exe -m pip install -r challenge2/requirements-evaluation.txt
.venv\Scripts\python.exe challenge2/denoise.py --input "D:/dataset/validation/noisy" --output output --device cuda
.venv\Scripts\python.exe challenge2/evaluate.py --dataset "D:/dataset" --output output
```

`evaluate.py`는 모든 출력 저장과 완료 표식을 확인한 뒤에만 Validation CSV 및 Clean을 읽습니다. 실제 `pesq(16000, reference, output, 'wb')`와 직접 제곱오차 SNR을 계산하고, 164개 파일을 제외 없이 산술평균합니다. 정답에 맞춘 음량 조절이나 시간 정렬을 하지 않습니다. Windows에서 `pesq` 설치 시 C/C++ 빌드 도구가 필요할 수 있습니다. 추론에는 `pesq`가 필요하지 않습니다.

- 전체 수치: [results/summary.csv](results/summary.csv)
- 선택 후보의 실제 평가: [evaluation.json](results/experiments/pcs_25_dpdf_mix10/evaluation.json)
- 파일별 PESQ/SNR: [per_file_scores.json](results/experiments/pcs_25_dpdf_mix10/per_file_scores.json)
- 선택 후보의 처리된 Validation WAV 164개: [selected_validation_output.zip](artifacts/selected_validation_output.zip)
- 실행 모델과 SHA-256: [model_manifest.json](model_manifest.json)

선택한 3.3556 후보 외에 강한 보정의 최고 점수는 3.3804였으나 SNR과 음성 보존을 함께 고려해 기준 후보로 채택하지 않았습니다. 마지막 Vocos 재합성 결과는 2.6611로 하락하여 채택하지 않았습니다. 모든 숫자는 공개 Validation의 실험 결과이며, 실험별 출력만으로 매긴 SQUIM/DNSMOS 추정치와 실제 PESQ를 구분해 기록했습니다.

## 데이터 사용 조건과 학습 기록

- 이 단계에서 제공된 Train/Validation **Clean은 출력 저장 후 별도 수치 채점에만** 사용했습니다. 추론·학습·증강·교사 모델·손실·출력 보정에는 넣지 않았습니다.
- 공개된 외부 사전학습 모델과 구현은 사용했습니다. 출처와 라이선스는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있습니다.
- 제공된 과제의 완성본/모범답안 코드는 이 단계의 구현과 탐구에 사용하지 않았습니다.
- 이전 정책에서 제공 Clean으로 학습했던 로컬 2차 실험 결과는 삭제했으며 재사용하지 않았습니다. 그 자료는 이 폴더에 포함하지 않았습니다.
- 추가 자기학습은 **Train/Noisy 192개에서 모델 추정 자료를 만든 뒤, 168개를 학습에 사용**했습니다. 24개는 학습에서 제외했습니다. Clean, Validation 음성 또는 실제 PESQ 라벨을 학습에 쓰지 않았습니다. 해당 학생 모델은 선택 후보를 넘지 못해 기본 추론에 사용하지 않습니다.
- 자체 미세조정 가중치: `noisy_selftrain/checkpoints/step64.pt`, `step128.pt`. 입력 명세·검증·수치 안정성 수정 기록은 `research/noisy_selftrain/`에 있습니다. 원본 Noisy/Clean과 대용량 추정 학습 캐시는 포함하지 않았습니다.

## 과거 실험 재현 범위

`research/`에는 이번 단계에서 작성한 연구 스크립트와 결합 레시피를 보존했습니다. 폴더 루트를 이 위치에 맞췄고, 원래 PC의 데이터 경로는 상대 `./dataset` 기본값으로 치환했습니다. 데이터 위치를 받는 스크립트는 `--dataset`, `--noisy` 인자로 실제 위치를 지정합니다. 배치 채점 스크립트는 저장소 루트의 `dataset/`를 사용합니다. 이 스크립트들은 Intel XPU 연구 환경에서 실행한 실험용 코드로, 일부는 XPU 및 고정된 164개/192개 자료를 가정합니다. 일반 입력 폴더의 실행용 코드는 위의 `denoise.py`입니다.

선택되지 않은 외부 대형 모델의 가중치, SQUIM/Vocos 등 추가 모델과 연구 의존성은 기본 추론에 필요하지 않습니다. 해당 출처·고정 버전·원래 체크포인트 해시는 `research/provenance/` 및 추가 다운로드 안내에 기록했습니다. 재현하려면 `requirements-research.txt`와 해당 외부 가중치가 추가로 필요합니다. 스크립트의 과거 진술(예: 당시 GitHub 미수정 여부)은 그 실험 시점의 기록입니다.

```powershell
.venv\Scripts\python.exe -m pip install -r challenge2/requirements-research.txt
.venv\Scripts\python.exe challenge2/research/download_optional_models.py --models semamba vocos squim frcrn moss48
```

선택한 모델의 추론에는 이 추가 다운로드가 필요하지 않습니다. 원래 Noisy 자기학습 캐시는 제외했으므로 자기학습을 다시 하려면 `prepare_noisy_teacher.py --noisy 실제데이터/train/noisy`로 재생성합니다. 기존 체크포인트로 추론만 할 때는 재생성이 필요하지 않습니다. 연구 모델의 선택되지 않은 대형 가중치는 실수로 Git에 추가되지 않도록 제외했습니다.

`verification/reproduction.json`은 대표 3개 파일의 XPU 재실행 결과가 원래 선택 후보와 샘플 단위로 일치함을 기록합니다. 전체 164개 평균 수치의 출처는 위의 원래 평가 결과입니다. CPU/CUDA 등 다른 부동소수점 백엔드에서는 작은 수치 차이가 생길 수 있습니다. WAV 입력·출력은 SoundFile을 사용하므로 FFmpeg를 요구하지 않으며, 사용하지 않는 외부 보조 모듈의 FFmpeg 경고는 WAV 처리에 영향을 주지 않습니다.
