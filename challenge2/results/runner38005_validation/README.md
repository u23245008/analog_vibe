# 3.8005 실행본 평가 결과

| 측정 | 파일 수 | 평균 PESQ-WB | 평균 SNR (dB) |
|---|---:|---:|---:|
| 원래 고정 연구 산출물 | 164 | 3.800461356 | 21.164128159 |
| main.py로 새로 처리한 결과 | 164 | 3.800427133 | 21.163985522 |

공개 Validation 164개에 동일한 가중치를 적용했으며 제외 파일은 0개입니다. 히든 테스트 결과가 아닙니다. 출력은 16 kHz 모노 PCM16, 48,000샘플로 원래 파일명을 유지했습니다. 모든 출력이 저장된 뒤 별도 채점 프로세스에서만 Clean을 읽었으며 Clean에 맞춘 음량·지연 보정은 하지 않았습니다.

`evaluation.json`은 평균, `per_file_scores.json` 및 `.csv`는 파일별 수치, `output_manifest.json`은 새 출력 164개의 해시입니다. `fresh_runner_summary.json`은 전체 실행 요약, `environment.json`은 환경, `fresh_download.json`은 기존 실행본의 GitHub 새 다운로드와 자산 검증 기록입니다. 원래 기록의 경로와 커밋은 측정 당시 상태를 가리킵니다.

전체 실행은 Intel Arc 140V XPU에서 약 4시간 39분 걸렸습니다. CPU는 별도 환경에서 Noisy 한 파일의 전체 처리까지 검증했으며, CPU/CUDA의 전체 164개 재현 수치는 미측정입니다. CPU 검증의 한 파일을 전체 평균으로 해석하지 마세요.

이번 main 정리는 추론에 필요한 원본 코드·가중치를 유지하면서 연구 폴더를 `runtime_sources/`로 분리한 패키지 정리입니다. `slim_package_verification.json`에 이번 구성의 소스·자산 동일성 및 실행 점검을 기록합니다. 폴더 정리만으로 새 PESQ 측정값을 주장하지 않습니다.

재현: 저장소 루트 README대로 설치하고 제공 Validation Noisy 164개를 원래 이름과 함께 `main.py`로 처리한 후, `challenge2/evaluate.py`를 별도로 실행합니다. 입력 묶음과 인접 파일 여부에 따라 결과가 달라질 수 있습니다.
