# 외부 구현·가중치 출처

공개 구현의 원래 저작권 문구와 저장된 라이선스 파일을 `external/`에 보존했습니다. 기존 실행기의 모델 고지는 [상위 안내](../THIRD_PARTY_NOTICES.md)도 참고합니다. 체크포인트별 원래 다운로드 주소·버전·해시는 `external/checkpoints/`의 JSON 기록을 확인합니다. `snapshot_manifest.json`은 실제 포함한 가중치를 별도로 열거합니다. 메타데이터가 존재하더라도 비채택 모델의 가중치가 포함됐다는 뜻은 아닙니다.

주요 추가 자료:

- GAP-URGENet: <https://github.com/Xiaobin-Rong/gap-urgenet>. 이 스냅샷에 보존한 공개 버전과 해시는 `external/gap-urgenet/source.json` 및 체크포인트 기록을 따릅니다. MIT 라이선스 원문은 `external/gap-urgenet/LICENSE`에 있습니다. 이 기본 모델에서 제공 Train Noisy만 사용해 추가 학습한 체크포인트를 별도로 보존했습니다.
- SGMSE: <https://github.com/sp-uhh/sgmse>, revision `1961cf4483e37df1bb92ccf0eb8b28bf6f44cb0e`. MIT 라이선스 및 NCSN++ 파일 내 Apache-2.0 고지를 보존했습니다. 논문: Richter, de Oliveira, Gerkmann, “Investigating Training Objectives for Generative Speech Enhancement”, <https://arxiv.org/abs/2409.10753>. 이번 reduced-step 및 warm-start 실험은 기본 설정의 완전한 재현으로 주장하지 않습니다. 비채택 대형 가중치는 포함하지 않았습니다.
- SETTA/BLINC: <https://github.com/tobiaaa/SETTA>, revision `f3e92fdd48ce3fcdd9471a0e74ea45a659756c66`. GPL-3.0 라이선스 원문과 해당 소스는 `external/SETTA_BLINC/`에 있습니다. `calibrate_blinc_r12.py`는 그 공개 SPP 계산 함수를 불러오며 고정 계수·제한된 보정을 사용하는 연구 래퍼입니다. 원래 소스 및 라이선스를 함께 보존했습니다. 논문: Raichle, Gavrilko, Yang, “BLINC: Blind Calibration For Training-Free Speech Enhancement Adaptation”, <https://arxiv.org/abs/2609.21898>. 전체 논문의 재현으로 주장하지 않습니다.

나머지 공개 소스의 정확한 파일·원본 해시·복사본 해시는 `source_inventory.json`, 각 디렉터리의 `source.json` 및 원래 파일 헤더를 참고합니다. 외부 프로젝트의 라이선스가 우리 자체 코드 전체에 일괄 적용된다고 주장하지 않습니다. 외부 코드에 있는 학습 예제는 과제에서 배포한 답안 코드가 아니며, 제공 Clean을 학습에 사용한 구현을 실행한 것이 아닙니다.
