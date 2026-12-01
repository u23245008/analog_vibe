# analog_vibe — 2차 음성 잡음 제거 챌린지

최신 수치 후보는 **PESQ-WB 3.8005 / SNR 21.1641 dB** (`r99_native_ceiling150`)입니다. 제공 Validation 164개 전체의 평균이며 히든 테스트 점수는 아닙니다.

**[2026-12-01 연구 스냅샷과 재구성 안내](challenge2/research_20261201/README.md)**

- 새 후보와 기존 청취 선호 기준 3.7743의 출력 164개씩, 마지막 단계 재구성 도구, 연구 코드·선택 가중치·실험 결과를 보존했습니다.
- 3.8005 후보의 사용자 청취 확인은 아직 대기 중입니다. 기존 청취 선호 기준은 별도로 유지합니다.
- 이전 [3.6900 연구 스냅샷](challenge2/research_20261129/README.md)은 그대로 보존했습니다.
- 모델 가중치는 Git LFS로 받습니다: `git lfs install`, `git lfs pull`.

이번 브랜치는 **연구 스냅샷**입니다. 3.8005 전체 알고리즘을 임의의 새 Noisy 입력에 적용하는 범용 제출 패키지 이식은 포함하지 않습니다. 아래 `challenge2/denoise.py`는 이전 **3.3556** 실행기이며, 3.8005 점수의 실행 명령으로 사용하지 않습니다. 이전 루트 설명은 [이전 README](README_3.3556_history.md)에 보존했습니다.

제공 Clean은 출력 저장 후 별도 수치 채점에만 사용했고, 새 스냅샷에는 원본 Noisy/Clean 음성과 과제 답안 코드를 포함하지 않았습니다.

## 이전 3.3556 실행기 안내

아래 설명과 명령은 **PESQ-WB 3.3556 / SNR 16.4883 dB**인 이전 실행기에 해당합니다.

실행 코드·가중치·설치 방법·평가 결과·연구 기록은 **[challenge2/README.md](challenge2/README.md)**에 있습니다.

```powershell
python -m pip install -r challenge2/requirements.txt
python challenge2/denoise.py --input input --output output
```

CPU가 기본값입니다. PyTorch의 CPU/CUDA/XPU 설치 방법과 재현 안내는 위 문서를 확인합니다. 3.3556 버전은 **`challenge2/denoise.py`**를 실행합니다.

- [전체 실험 수치](challenge2/results/summary.csv)
- [현재 후보의 전체 Validation 평가](challenge2/results/experiments/pcs_25_dpdf_mix10/evaluation.json)
- [모델 출처·해시](challenge2/model_manifest.json)

과거 Train Clean 지도학습 CNN의 코드·가중치·실험 결과는 2026-11-30 현재 브랜치에서 제거했습니다. 현재 Noisy-only 실행기와 연구 자료는 유지합니다. 이 삭제는 과거 Git 커밋을 변경하지 않습니다.
