# analog_vibe — 2차 음성 잡음 제거 챌린지

최신 연구 후보는 **PESQ-WB 3.8005 / SNR 21.1641 dB** (`r99_native_ceiling150`)입니다. 제공 Validation 164개 전체의 평균이며 히든 테스트 결과는 아닙니다.

**[2026-12-01 연구 스냅샷과 재구성 안내](challenge2/research_20261201/README.md)**

- 코드·선택 가중치·실험 결과와 새 후보/기존 선호 기준 3.7743의 출력 164개씩을 보존했습니다.
- 새 3.8005 후보의 사용자 비교 청취 확인은 대기 중입니다.
- Git LFS로 가중치와 ZIP을 받습니다: `git lfs install`, `git lfs pull`.
- **3.8005는 연구 산출물입니다. 아래 `main.py` 실행기는 3.69 버전이며, 3.8005 범용 추론 실행기로 이식한 상태는 아닙니다.**

## 기존 3.69 범용 실행기와 검증 결과

새 `main.py` 실행기로 원본 Noisy **164개를 다시 처리한 실측 평균은 PESQ-WB 3.6891 / SNR 19.7731 dB**입니다. 기존 연구 기준 `r11_joint_r11`은 **3.6900 / 19.9831 dB**입니다. PESQ는 거의 유지됐지만 SNR은 약 **0.21 dB 낮아**, 두 지표가 완전히 같다고 주장하지 않습니다. 히든 테스트 점수는 아닙니다.

| 검증 164개 전체 | PESQ-WB | SNR (dB) |
|---|---:|---:|
| 기존 연구 산출물 | 3.6899931140 | 19.9830852619 |
| 새 실행기, CUDA | 3.6890739173 | 19.7730583281 |
| 차이 | -0.0009191967 | -0.2100269338 |

[실측 평가](challenge2/results/runner369_validation/evaluation.json), [파일별 점수](challenge2/results/runner369_validation/per_file_scores.json), [입출력·출처 검증](challenge2/results/runner369_validation/verification.json), [새 파일 CPU 시험](challenge2/results/runner369_validation/new_input_smoke.json)을 확인할 수 있습니다. 모든 파일을 포함했고 정답에 맞춘 음량·시간 보정은 하지 않았습니다. 마지막 예측을 FP32로 다시 계산한 비교도 SNR 차이를 해소하지 못해 기존 BF16 경로를 유지했습니다.

**[2026-11-29 연구 스냅샷과 재현 안내](challenge2/research_20261129/README.md)**

- 기준 출력 164개, 마지막 결합 재구성 도구, 연구 코드와 선택 학습 가중치를 보존했습니다.
- 전체 완료 실험 1,356개 설정과 마지막 추가 실험 116개 설정의 결과를 포함합니다.
- 이전 스냅샷 당시 추가 실험의 최고 PESQ는 3.69035였으며, 해당 기록과 실행기는 보존했습니다. 최신 3.8005 연구 후보는 위의 새 스냅샷에서 확인합니다.
- 모델 가중치는 Git LFS로 받습니다: `git lfs install`, `git lfs pull`.

새 WAV를 처리하는 **3.69 실행기는 루트 `main.py`**입니다. `challenge2/denoise.py`는 이전 **3.3556** 실행기로 보존했습니다.

제공 Clean은 출력 저장 후 별도 수치 채점에만 사용합니다. 새 실행기는 기존 연구의 고정 Train-Noisy 참조 자료를 사용하며, Validation 처리본이나 과거 파일별 분기 목록을 추론에 재사용하지 않습니다.

## 새 음성 처리: 3.69 실행기

Python 3.12 이상에서 저장소 루트에서 실행합니다. 최초 설치에는 인터넷이 필요하고, 가중치와 참조 자료 준비가 끝나면 오프라인으로 처리합니다.

```powershell
git lfs install
git lfs pull --include "challenge2/artifacts/runner369_bank.zip,challenge2/research_20261129/external/checkpoints/gap-urgenet/Predictor.pt,challenge2/research_20261129/noisy_adaptation_r11/checkpoints/ema_step0192.pt" --exclude ""
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r challenge2/requirements-369.txt
.venv\Scripts\python.exe challenge2/prepare_369.py
.venv\Scripts\python.exe main.py --input input --output output
```

`--input`에 WAV 한 개 또는 WAV 폴더를 지정합니다. 하위 폴더 구조를 유지해 PCM-16 WAV로 저장하고, 샘플링 주파수·샘플 수·채널 수를 유지합니다. 여러 채널은 모노로 평균한 후 처리한 소리를 모든 채널에 기록합니다. 내부에서는 16 kHz·3초로 나누어 처리하며 짧은 구간은 반사 패딩합니다. 원래 16 kHz·모노·3초 입력은 샘플 단위로 그대로 모델에 전달합니다.

CUDA/XPU가 사용 가능하면 자동 선택하며 `--device cuda`, `--device xpu`, `--device cpu`로 지정할 수도 있습니다. CUDA/XPU에는 해당 장치용 PyTorch/TorchAudio 빌드가 필요합니다. Windows에서는 `run_369.cmd`를 실행하거나 그 파일 위에 입력 파일/폴더를 끌어다 놓아도 됩니다. 기본 출력은 `output/`입니다. 기존 출력 교체에는 `--overwrite`가 필요합니다.

3.69는 여러 신경망과 통계 처리 단계를 사용하는 **오프라인 폴더 처리 방식**으로 실행 시간이 깁니다. 같은 폴더의 입력들에서 공통 잡음을 찾고, `*_seg0001_noisy.wav` 형식의 인접 파일을 문맥으로 사용합니다. 일반 이름의 파일이나 인접 파일이 없으면 반사 패딩을 사용합니다. 입력 파일의 조합이 달라지면 결과도 달라질 수 있으며, 새 음성의 PESQ가 항상 3.69라는 뜻은 아닙니다. 긴 음성은 3초 경계에서 처리 차이가 들릴 수 있습니다.

`challenge2/artifacts/runner369_bank.zip`은 약 443 MB의 고정 참조 자료입니다. **Train Noisy 1,296개와 모델이 추정한 잡음 잔차를 포함**하며, Clean과 Validation 음성은 포함하지 않습니다. 원래 훈련용 Noisy를 직접 갖고 있으면 다음 명령으로 다시 만들 수도 있습니다.

```powershell
.venv\Scripts\python.exe challenge2/prepare_369.py --train-noisy "D:/dataset/train/noisy" --device cuda
```

처리 중간 결과·입력 SHA-256·단계별 출처는 `challenge2/.runtime369/jobs/`에 저장합니다. 중단 후 입력이 같을 때 로그의 작업 폴더를 `--work-dir`로 지정하고 `--resume`을 붙입니다. 코드·가중치가 바뀌면 새 작업 폴더를 사용합니다. 평가 프로그램은 추론과 분리돼 있습니다. CPU에서는 마지막 예측을 FP32로 계산합니다.

```powershell
.venv\Scripts\python.exe -m pip install -r challenge2/requirements-evaluation.txt
.venv\Scripts\python.exe main.py --input "D:/dataset/validation/noisy" --output output --device cuda
.venv\Scripts\python.exe challenge2/evaluate.py --dataset "D:/dataset" --output output
```

## 이전 3.3556 실행기 안내

아래 설명과 명령은 **PESQ-WB 3.3556 / SNR 16.4883 dB**인 이전 실행기에 해당합니다.

실행 코드·가중치·설치 방법·평가 결과·연구 기록은 **[challenge2/README.md](challenge2/README.md)**에 있습니다.

```powershell
python -m pip install -r challenge2/requirements.txt
python challenge2/denoise.py --input input --output output
```

이전 3.3556 실행기는 CPU가 기본값입니다. 위 역사 자료의 실행 명령은 **`challenge2/denoise.py`**이며, 새 3.69 실행기는 루트 **`main.py`**입니다.

- [전체 실험 수치](challenge2/results/summary.csv)
- [현재 후보의 전체 Validation 평가](challenge2/results/experiments/pcs_25_dpdf_mix10/evaluation.json)
- [모델 출처·해시](challenge2/model_manifest.json)

과거 Train Clean 지도학습 CNN의 코드·가중치·실험 결과는 2026-11-30 현재 브랜치에서 제거했습니다. 현재 Noisy-only 실행기와 연구 자료는 유지합니다. 이 삭제는 과거 Git 커밋을 변경하지 않습니다.
