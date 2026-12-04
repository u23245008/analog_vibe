# 3.8005 제출본의 클라우드 실행

이 실험 브랜치는 기존 main을 수정하지 않고 Colab 실행 절차만 추가합니다.
실제 모델·가중치·추론 방식의 기준은
0d6b27a5925a9a9026fadd4400b43dacd2374047 입니다.

[Colab에서 열기](https://colab.research.google.com/github/u23245008/analog_vibe/blob/codex/colab-hosted-38005-20261204/cloud/colab/validation_38005.ipynb)

## 실행

1. Colab의 호스팅 GPU 런타임을 선택합니다. PC의 로컬 런타임을 연결하지 않습니다.
2. 첫 셀의 Drive 폴더 링크 칸에 제공된 데이터 폴더를 입력합니다.
3. Google 인증을 직접 완료하고 위에서부터 셀을 실행합니다.
4. Colab 서버가 코드·가중치·데이터를 받아 검증 164개 전부를 처리합니다.
5. 결과는 내 Drive의 새 비공개 폴더에 저장합니다. 원본 Drive 자료는 수정하지 않습니다.

데이터 폴더에는 validation/samples.csv와 Noisy/Clean WAV가 있거나,
그 구조를 포함한 데이터 ZIP 하나가 있어야 합니다. 데이터 링크·음성·인증정보는
공개 GitHub 코드에 포함하지 않습니다. 제공된 164개 파일명도 확인합니다.

PC에는 모델, 음성, 실험 중간 파일을 다운로드하는 단계가 없습니다.
브라우저·앱의 캐시나 대화 기록까지 0바이트임을 보장하는 뜻은 아닙니다.

## Clean 사용 범위

Noisy 복원은 Clean 경로와 PESQ 가져오기를 차단한 별도 프로세스에서 실행합니다.
출력이 모두 생성된 뒤 SHA-256 목록으로 고정하고, 그 다음에 Clean WAV를 준비합니다.
기존 제출본의 challenge2/evaluate.py를 별도 프로세스에서 실행해
PESQ-WB @ 16 kHz와 원래 파형 기준 SNR을 계산합니다.
시간 정렬·음량 맞춤·정답 잡음 삽입·파일별 정답 점수에 의한 분기는 하지 않습니다.
평가 오류나 누락 파일을 임의의 점수로 대체하지 않습니다.

## 저장공간

모든 큰 파일은 /content/analog_vibe_cloud 아래의 Colab VM에만 생성됩니다.
Git 저장소를 복제하지 않고 소스 ZIP과 검증된 자산을 직접 받아,
로컬 Git LFS 임시 사본이 누적되던 경로를 사용하지 않습니다.
가중치·Train-Noisy 참조 뱅크는 VM 안에서 한 번만 준비해 재사용합니다.
결과 업로드에 성공한 뒤 해당 실행의 큰 job 중간 폴더를 제거합니다.
실패했을 때는 결과를 먼저 확보할 수 있도록 중간 폴더를 자동 삭제하지 않습니다.

최종 결과: evaluation.json, per_file_scores.csv, enhanced_validation.zip,
run_audit.json, inference_records.zip. 원본 Clean 음성을 결과 ZIP에 넣지 않습니다.

Colab GPU와 실행 시간은 보장되지 않습니다. 이 노트북은 SSH 터널이나
외부 실행 우회 없이 Colab 노트북 UI에서 실행합니다. 유료 자원은 자동 구매하지 않습니다.

## 검증

GitHub Actions에서 노트북·Python 문법, 제공 Clean 접근 차단, 출력 누락 검사,
채점기의 시간·음량 무보정, PESQ 라이브러리 동작을 합성 신호로 확인합니다.
이 자동 검사는 실제 모델의 164개 성능 평가를 대신하지 않습니다.
실제 측정은 Colab 실행 후 기록하며, 과거 3.800427133 점수를 새 결과로 복사하지 않습니다.

The hosted run also freezes nine fixed pipeline checkpoints before any provided Clean WAV is available. Keep the cloud job temporarily (cleanup_intermediates=False) for subsequent stage comparisons; this avoids regenerating the full ensemble. stage_audit.score_stages uses the unmodified published scorer after the freeze and never chooses outputs per file from scores. Intermediate files remain on the hosted VM only.

After full inference and scoring, single_r11.py evaluates the unchanged R11 GAP predictor on the same 164 Noisy inputs at its native output level. A Noisy anchor supplies filename/format checks only; its values do not set output gain. The prediction process is guarded against Clean/PESQ access. It freezes all outputs before the separate published scorer runs. Inference time includes model loading. Weights are checked against the pinned asset SHA-256; results are kept in the same private Drive result folder, with unique scoring filenames.

cache_snapshot.py privately preserves only the two expensive CleanMel estimate sets (164 original inputs and 53 shared-noise inputs), plus source/input/output hashes and detailed logs. This is a Validation research cache and is never used for training or hidden-set submission inference. No provided Clean audio or metric labels are included in the estimate cache. Drive uploads are checked by size and MD5. The benchmark's original Noisy corpus fingerprint was independently matched to all 164 original Challenge-2 WAVs without writing local audio or model files.

The notebook now pins its cloud helper source to commit ebfd6e6079a7d1ebf6405dcad0752cdfc2cf0632 instead of resolving the moving branch at runtime. Keep the notebook and its pinned helper revision together; this avoids mixing newer modules with an older download list after a cloud session reset. Main algorithm/weight source remains pinned independently to 0d6b27a5925a9a9026fadd4400b43dacd2374047.

The optional final PostNet benchmark uses the same equations, weights and Noisy-derived parent estimates, with FP32 CUDA and TF32 disabled. It writes a separate output folder, freezes both CPU/CUDA results, checks every PCM16 sample, then runs the published PESQ/SNR scorer on both 164-file sets. The baseline output is never replaced. Reported speed compares the same processing-loop timing window; GPU wall time including model load is also recorded. Equivalence is decided only after actual sample and metric comparisons.


## 실행 도중 백업과 재개

첫 GPU 실행은 2026-12-04 Colab GPU 사용량 제한으로 중단됐습니다.
기본/공유 CleanMel과 r59까지 완료됐고 r64 CPU 보정 진행 중이었지만,
당시 백업이 최종 단계에만 있어 VM 종료 전 중간 WAV를 Drive에 보존하지 못했습니다.
이 실행에서 새 PESQ·SNR을 측정하지 않았습니다. 과거 점수로 대체하지 않습니다.

다음 실행부터 `resume_backup.py`는 초기 입력 준비 후와 약 10분마다
Noisy 입력, 코드·환경 식별 정보, 복원 중간 결과와 단계 기록의 변경분을
같은 비공개 Drive 결과 폴더에 저장합니다. 모델 가중치·고정 참조 뱅크는
중복 저장하지 않고 원래 해시 검증 절차로 다시 준비합니다.
Clean 파일과 채점 지표는 추론 재개 백업에서 제외합니다.

저장할 파일을 읽는 동안 추론 프로세스 그룹만 잠시 멈춥니다.
압축 캡처가 끝나면 추론을 재개하고 업로드합니다. 업로드 크기·MD5와
파일별 SHA-256을 확인한 뒤에만 최신 재개 목록을 갱신합니다.
변경되지 않은 파일은 이전 ZIP을 참조하므로 매번 전체를 업로드하지 않습니다.
백업 실패는 추론을 중단시킵니다. 최종 추론 소요 시간에는 이 백업 부담도 포함됩니다.

새 Colab VM에서 동일한 고정 코드·패키지·장치 정밀도를 준비하고,
노트북의 `RESUME_FOLDER_URL`에 직전 결과 폴더를 입력하면
검증된 상태를 같은 전용 작업 경로로 복원한 뒤 제출 실행기의 `--resume`를 호출합니다.
출력 파일명·입력 바이트·코드·패키지·정밀도가 다르면 재개를 거부합니다.
완료 표시가 없는 처리 단계는 다시 실행되므로, 진행 중이던 단계의 시간이
전부 보존된다는 뜻은 아닙니다. 추론 코드·가중치·처리 순서는 변경하지 않습니다.

이 재개 기능의 파일 무결성·변경분 처리·중단 제어는 클라우드 자동 검사로 확인합니다.
실제 GPU VM 간 재개와 164개 모델 성능은 GPU 사용 가능 후 별도로 확인해야 합니다.
PC에 큰 파일을 다운로드하거나 main을 수정하는 절차는 없습니다.
