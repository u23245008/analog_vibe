# analog_vibe — 2차 음성 잡음 제거 챌린지

현재 선호 버전은 **PESQ-WB 3.3556 / SNR 16.4883 dB**입니다. 제공된 Validation 164개 전체의 저장 WAV를 평가한 결과이며 목표 3.5는 아직 달성하지 못했습니다.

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
