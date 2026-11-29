# analog_vibe — 2차 음성 잡음 제거 챌린지

현재 연구 기준은 **PESQ-WB 3.6900 / SNR 19.9831 dB** (`r11_joint_r11`)로 유지합니다. 제공 Validation 164개 전체의 평균이며 히든 테스트 점수는 아닙니다.

**[2026-11-29 연구 스냅샷과 재현 안내](challenge2/research_20261129/README.md)**

- 기준 출력 164개, 마지막 결합 재구성 도구, 연구 코드와 선택 학습 가중치를 보존했습니다.
- 전체 완료 실험 1,356개 설정과 마지막 추가 실험 116개 설정의 결과를 포함합니다.
- 추가 실험의 최고 PESQ는 3.69035로 상승 폭이 작아 기준을 교체하지 않았습니다. 목표 3.8은 아직 달성하지 못했습니다.
- 모델 가중치는 Git LFS로 받습니다: `git lfs install`, `git lfs pull`.

이번 브랜치는 **연구 스냅샷**입니다. 3.6900 전체 알고리즘을 임의의 새 Noisy 입력에 적용하는 범용 제출 패키지 이식은 포함하지 않습니다. 아래 `challenge2/denoise.py`는 이전 **3.3556** 실행기이며, 3.6900 점수의 실행 명령으로 사용하지 않습니다. 이전 루트 설명은 [이전 README](README_3.3556_history.md)에 보존했습니다.

제공 Clean은 출력 저장 후 별도 수치 채점에만 사용했고, 새 스냅샷에는 원본 Noisy/Clean 음성과 과제 답안 코드를 포함하지 않았습니다. 기존 루트 CNN 자료는 별도 역사 자료이며 이번 연구에서 분석·참조하지 않았습니다.

## 이전 3.3556 실행기 안내

아래 설명과 명령은 **PESQ-WB 3.3556 / SNR 16.4883 dB**인 이전 실행기에 해당합니다.

실행 코드·가중치·설치 방법·평가 결과·연구 기록은 **[challenge2/README.md](challenge2/README.md)**에 있습니다.

```powershell
python -m pip install -r challenge2/requirements.txt
python challenge2/denoise.py --input input --output output
```

CPU가 기본값입니다. PyTorch의 CPU/CUDA/XPU 설치 방법과 재현 안내는 위 문서를 확인합니다. 현재 버전은 루트의 `main.py` 대신 **`challenge2/denoise.py`**를 실행합니다.

- [전체 실험 수치](challenge2/results/summary.csv)
- [현재 후보의 전체 Validation 평가](challenge2/results/experiments/pcs_25_dpdf_mix10/evaluation.json)
- [모델 출처·해시](challenge2/model_manifest.json)
- [기존 CNN 실험 설명](README_CNN_history.md)

기존 루트 CNN 코드와 기록은 보존했습니다. 그 실험은 이번에 추가한 Noisy-only 연구 단계 및 현재 선호 후보와 별개이며, 이번 구현/추론에서는 참조하지 않았습니다.
