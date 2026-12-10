# analog_vibe — 범용성 검증 모델 3.8382

**2조 상하이조 / 2차 음성 잡음 제거 챌린지**

이 브랜치는 **r261_wave_s35 한 모델의 실행 코드·가중치·설정·설치 안내·평가 결과**만 제공합니다. 기본 실행은 이 모델입니다. runner38005·runner38365와 그 자산은 선택 모델의 필수 앞단 의존 구성입니다. 다른 후보의 실험 프로그램·전체 연구 이력·과제 Clean·외부 학습 음성·과거 Validation 처리 WAV는 포함하지 않습니다. 기존 main은 그대로 보존합니다.

## 설치와 실행

검증 환경: **Python 3.13 / PyTorch 2.11.0 계열 / Intel Arc 140V XPU**. Git LFS를 먼저 설치하세요. Windows 긴 경로를 위해 core.longpaths 옵션을 사용합니다.

```powershell
git -c core.longpaths=true clone --branch model/general-38382-20261210 --single-branch https://github.com/u23245008/analog_vibe.git
cd analog_vibe
git lfs install
git lfs pull
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py --input input --output output
```

Linux에서는 `.venv/bin/python`을 사용합니다. CUDA/XPU용 Torch와 TorchAudio는 해당 장치용으로 먼저 설치하세요. `--device cpu`, `--device cuda`, `--device xpu`를 지원하며 기본은 자동 선택입니다. CPU/CUDA 전체 점수 동일성은 측정하지 않았습니다. Windows에서는 `run.cmd`로도 실행할 수 있습니다.

`input/`의 모든 WAV마다 **`output/` 바로 아래에 같은 파일명**으로 저장합니다. 입력의 샘플링 주파수·샘플 수·채널 수를 유지합니다. 공식 16 kHz 모노 3초 입력은 **48,000샘플**입니다. 다채널은 모노 처리 후 채널 수를 복원합니다. 입력과 출력 폴더를 분리하세요. 기존 WAV 교체에는 `--overwrite`가 필요합니다. 중복 이름이나 관련 없는 출력 WAV는 오류로 처리합니다.

가중치·설정과 고정 Train Noisy 참조 ZIP이 포함되어 **추론 중 다운로드가 필요 없습니다**. 자산은 실행 전 SHA-256으로 확인합니다. LFS 포인터만 받은 경우 `git lfs pull`을 실행하세요. 모델 여러 개를 순차 실행하므로 시간이 오래 걸리고 충분한 디스크 공간이 필요합니다. 첫 실행과 중단 재개 예시는 다음과 같습니다.

```powershell
python main.py --input input --output output --device xpu --work-dir work/job1
python main.py --input input --output output --device xpu --work-dir work/job1 --resume
```

첫 실행 시 작업 폴더는 존재하지 않아야 합니다. 재개 시 동일한 입력·장치·코드·가중치를 유지하세요. 기본 작업 위치는 `challenge2/.runtime38382/`입니다.

## 선택 모델의 평가 결과

| 평가 자료 | 파일 수 | 평균 PESQ-WB | 평균 SNR(dB) |
|---|---:|---:|---:|
| 과제 Validation 선택 후보 | 164 | **3.8382257005** | **22.2064755186** |
| 새 외부 자료의 보존 기준 모델 | 32 | 3.3258700222 | 17.5677413655 |
| 같은 새 외부 자료의 선택 후보 | 32 | **3.3354051076** | **17.5707011371** |

파일별 동일 가중치이며 제외 파일은 없습니다. [과제 평가 요약](challenge2/results/selected38382/evaluation.json), [과제 파일별 점수](challenge2/results/selected38382/per_file_scores.json), [외부32 평가](challenge2/results/selected38382/external32.json), [패키지 검증](challenge2/results/selected38382/deployment_verification.json)을 확인하세요.

과제164개 점수는 기존 Noisy 기반 중간 결과를 재사용한 비교입니다. **패키지를 처음부터 전체164개에 재실행한 점수는 아닙니다.** 새 외부32개는 새 Noisy부터 전체 시스템을 실행한 뒤 별도 채점했습니다. 새 녹음은 FLEURS 24개(24언어)와 MS-SNSD 8개입니다. 잡음원3개는 이전 평가와 재사용했습니다. 공개 사전학습 데이터와의 중복·화자 분리는 확정할 수 없습니다.

새32개에서 PESQ 상승17개, 동일11개, 소폭 하락4개이며 최대 하락은0.00685입니다. 언어별 하락·SNR·음성 크기 보존과 자체 추가학습의 held-noise 묶음 등13개 기준을 통과했습니다. **히든483개 점수나 모든 잡음에서의 개선을 보장하지 않습니다.** 이식·새 입력 실행의 실제 검증 범위는 위 JSON에 구분합니다.

## 모델과 가중치

`main.py` → `challenge2/denoise_38382.py` → `runner38382/pipeline.py`가 실행 경로입니다. 필수 앞단 복원 후, 선택된 복소 스펙트럼 보정 head와 독립 native 추정치로 기준 출력을 생성합니다. 외부 녹음으로 추가학습한 TFGridNet native 모델의 작은 변화를 Noisy 신뢰도에 따라 옮기고 보정 크기와 RMS를 제한합니다. native 강도0.45, 전체 강도0.35, 신뢰도 ceiling12dB/transition6dB를 모든 파일에 동일하게 적용합니다.

추가 가중치3개는 `challenge2/assets38382/weights/`에 있습니다. 파일명·크기·SHA와 고정 설정은 [manifest](challenge2/assets38382/manifest.json), 주요 학습 설정과 선택 근거는 [learning_metadata](challenge2/assets38382/learning_metadata.json)에 있습니다. 앞단 필수 가중치도 함께 포함합니다. 추론에는 평가 점수표·정답·과거 Validation 처리 WAV를 읽지 않습니다.

과제 Clean은 모든 출력 생성 후 **별도 수치 채점에만** 사용했습니다. 과제 답안 코드는 참고하지 않았습니다. 허용된 외부 Clean은 외부 학습 정답으로 사용했습니다. 공개 모델·외부 자료·자체 추가학습 출처는 [외부 출처](challenge2/THIRD_PARTY_NOTICES.md)에 기록했습니다.

앞단은 고정 Train Noisy 참조 자산, 현재 입력 묶음의 공통 잡음, 인접 세그먼트를 나타내는 파일명 문맥을 사용합니다. 입력 묶음·파일명에 따라 결과가 달라질 수 있습니다. 파일별 정답 기반 선택 규칙은 없습니다.

제출 시 팀명·제출 회차·실제 **커밋 해시**를 명시하세요. 이 브랜치는 모델 실행본이며 AI 활용 내역서와 최종 보고서는 포함하지 않습니다.
