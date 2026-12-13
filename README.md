# analog_vibe — r396 선택 모델

2조 상하이조 / 2차 음성 잡음 제거 챌린지

이 브랜치는 **r396_src1_t10**의 실행 코드, 필수 가중치·설정과 해당 모델의 평가 기록만 포함합니다. 기존 main은 변경하지 않습니다. runner38005, runner38365와 해당 자산은 선택 모델의 앞단 의존 구성입니다.

## 설치와 실행

Python 3.13 / PyTorch 2.11 계열에서 검증했습니다. 먼저 Git LFS를 설치하세요.

    git clone --branch model/pesq-383904-r396-20261213 https://github.com/u23245008/analog_vibe.git
    cd analog_vibe
    git lfs install
    git lfs pull
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe main.py --input input --output output

Linux에서는 .venv/bin/python을 사용합니다. CUDA/XPU 사용 시 해당 장치용 PyTorch·TorchAudio를 먼저 설치하세요. --device cpu, --device cuda, --device xpu를 지원하며 기본은 자동 선택입니다. 점수와 추가 단계 일치 검증은 Intel Arc140V XPU 및 CPU 보정에서 수행했습니다. CPU/CUDA 전체 점수의 동일성은 측정하지 않았습니다.

입력마다 output/ 바로 아래에 같은 이름의 WAV 하나를 저장하고 샘플링 주파수·채널 수·샘플 수를 유지합니다. 공식16kHz/모노/3초 입력은48,000샘플입니다. 다채널은 모노 복원 후 채널 수를 복원합니다. 입력과 출력을 다른 폴더로 지정하세요.

필요 가중치와 고정 Train Noisy 참조 자산은 저장소에 포함되어 추론 중 추가 다운로드가 필요 없습니다. LFS 포인터만 받았다면 git lfs pull을 실행하세요. 자산 SHA-256을 실행 전에 확인합니다.

    python main.py --input input --output output --device xpu --work-dir work/r396
    python main.py --input input --output output --device xpu --work-dir work/r396 --resume

코드·장치·입력이 달라지면 새 작업 폴더를 사용하세요. 기존 출력 교체는 --overwrite가 필요합니다. 여러 큰 모델과 Noisy 참조 검색을 순차 실행하므로 실행 시간이 깁니다. 이전 앞단의 XPU164개 실행만 약4시간39분이 걸렸으며, 이 브랜치 전체164개 실행 시간을 새로 측정하지는 않았습니다.

## 평가 결과와 검증 범위

| 대상 | 개수 | 평균 PESQ-WB | 평균 SNR(dB) |
|---|---:|---:|---:|
| 공개 Validation 연구 실행 |164|3.8390380595|22.1744378247|
| 새 외부 녹음 평가, 탐색적 추가 비교 |16|3.5576321632|17.2786529387|

모든 파일에 같은 가중치를 적용했고 제외 파일은 없습니다. 정답에 맞춰 출력의 음량·시간을 조정하지 않았습니다. **3.9 또는4.0을 달성한 모델이 아닙니다.** 이전 확인 기준과 PESQ 차이는 약0.000053입니다. 여러 후보를 비교한 뒤 얻은 미세한 차이이므로 명확한 성능 우위로 해석하지 않습니다. 외부16개 추가 비교도 탐색적이며, 히든483개의 점수나 모든 잡음에서의 우위를 보장하지 않습니다.

- [Validation 요약](challenge2/results/selected383904/evaluation.json)과 [파일별 점수](challenge2/results/selected383904/per_file_scores.json)
- [외부16개 비교](challenge2/results/selected383904/external16.json)와 [불확실성](challenge2/results/selected383904/uncertainty.json)
- [이식 검증](challenge2/results/selected383904/packaged_port16.json), [입출력 검사](challenge2/results/selected383904/entrypoint_format_smoke.json), [검증 범위](challenge2/results/selected383904/verification_scope.json)

Validation164개 수치는 기존 연구 실행 결과의 별도 채점값입니다. 새 패키지를 처음부터164개에 재실행한 값과 구분합니다. 추가 단계 이식 검증은 같은 코드의 앞단을 실제 Noisy16개에서 이미 실행한 작업에 새 패키지의 추가 추론을 적용해 연구 출력과 비교합니다. 새 패키지 전체164개의 cold 재실행은 수행하지 않았습니다. DNSMOS 음질 수치는 자동 추정이며 사람의 청취 평가가 아닙니다.

## 처리 경로와 가중치

main.py → challenge2/denoise_383904.py가 진입점입니다. 앞단 딥러닝 복원과 Noisy 기반 참조 처리 후, 외부 자료로 추가학습한 세 보정 head와 세 native 추정기를 사용합니다. 고정 잔차·위상 보정과 head 혼합 후22개 실수 계수의 복소 스펙트럼 보정을 적용합니다. 최종 계수와 Noisy 신뢰도 게이트는 모든 파일에 같은 규칙으로 적용합니다. 출력 RMS와 잔차 변화는 앞단 추정치로 제한합니다.

추가 가중치6개는 challenge2/assets383904/weights/, 최종 계수는 calibrator.json, 경로·SHA-256·전역 설정은 manifest.json에 있습니다. learning_metadata.json과 source_provenance.json은 선택 모델의 학습·코드 출처 기록입니다. 다른 후보의 가중치·연구 자료와 외부 학습 음성은 포함하지 않습니다.

공개 사전학습 모델과 허용된 외부 녹음 Clean을 사용한 추가학습을 포함합니다. 제공 Train Noisy로 만든 자체 추정 음성도 사용합니다. **과제 Clean은 모든 출력 생성 후 별도 PESQ·SNR 수치 채점에만 사용하고, 학습·추론·특징·파일별 규칙에는 사용하지 않습니다. 과제 답안 코드는 사용하지 않습니다.**

고정 Train Noisy 참조, 입력 묶음의 공통 잡음과 인접 세그먼트 문맥을 사용하므로 입력 묶음·파일명에 따라 결과가 달라질 수 있습니다. 출처와 라이선스는 [THIRD_PARTY_NOTICES](challenge2/THIRD_PARTY_NOTICES.md)를 확인하세요. 공개 모델의 학습 자료와 평가 자료의 중복을 완전히 확인한 것은 아닙니다.

## 별도 채점

추론 완료 후 평가용 패키지를 설치하고 실행합니다. DATASET은 제공 데이터 루트입니다.

    python -m pip install -r challenge2/requirements-evaluation.txt
    python challenge2/evaluate.py --dataset DATASET --output output

추론에는 과거 Validation 출력·점수·Clean WAV가 필요하지 않습니다. 제출할 때 이 브랜치의 커밋 해시와 팀명·회차를 명시하고 AI 활용 내역서는 별도로 작성하세요.

공유 prefix 계산의 수치 일치 검사가 실패하면 연구 cold 실행과 동일하게 수정하지 않은 모델 전체 forward로 대체합니다. 가중치·prefix 무결성 검사는 유지하며 허용 오차를 완화하지 않습니다.
