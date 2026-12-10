# 외부 모델과 구현 출처

선택한 추론의 외부 가중치는 `assets38005/manifest.json`의 고정 버전과 SHA-256으로 확인합니다. 외부 사전학습 데이터와 제공된 과제 Clean을 구분합니다. 외부 가중치를 직접 새로 학습한 것처럼 표시하지 않습니다.

| 구성 요소 | 출처 | 라이선스/비고 |
|---|---|---|
| ZipEnhancer | [ModelScope 모델](https://modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base), [구현](https://github.com/modelscope/modelscope/tree/987d79f0029f6438197a8093a406848467336dfd/modelscope/models/audio/ans) | Apache-2.0. 추론 코어에서 ModelScope 레지스트리 래퍼만 제외했습니다. |
| MossFormerGAN-SE-16K | [가중치](https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K), [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio/tree/6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61) | Apache-2.0. 공개 체크포인트의 옵티마이저만 제거했고 모델 텐서는 변경하지 않았습니다. vendored 패키지 초기화에서 사용하지 않는 CLI/레지스트리 래퍼를 제외했습니다. |
| MP-SENet DNS | [원 저자 구현 및 가중치](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792) | MIT, copyright Yexin Lu. 기본 추론에 쓰이지 않는 평가/그림 보조 코드를 vendored 추론 사본에서 제외했습니다. |
| DPDFNet-8 | [구현](https://github.com/ceva-ip/DPDFNet), [가중치](https://huggingface.co/Ceva-IP/DPDFNet/tree/dd6818d00f50c836fed43a6243ebe49116de5964) | Apache-2.0. `dpdfnet==0.6.0`, ONNX Runtime CPU 백엔드. |
| PCS 계열 후처리 | [SEMamba의 PCS400](https://github.com/RoyChao19477/SEMamba/blob/main/models/pcs400.py), [PCS](https://github.com/RoyChao19477/PCS) | 공개 주파수 가중치를 참고하되 강도를 0.25로 낮추고 RMS 유지 규칙을 적용했습니다. |

Apache-2.0 전문은 `external/licenses/Apache-2.0.txt`, MP-SENet의 MIT 고지는 `runtime_sources/external/MP-SENet/LICENSE`에 포함했습니다. 원 저자 파일의 저작권 고지를 보존했습니다.

## 3.8005 새 입력 실행기에 추가로 포함한 구성

- **CleanMel L map 및 Vocos**: [공개 가중치](https://huggingface.co/WestlakeAudioLab/CleanMel/tree/131972f1ed1ba705a24c402fd054862b6a17e348), 고정 revision `131972f1ed1ba705a24c402fd054862b6a17e348`. 추론에 map 체크포인트와 offline Vocos만 사용합니다. 구현 사본과 원 저작권 고지는 `runtime_sources/external/CleanMel/`에 보존했습니다. 모델 이름의 CleanMel은 공개 모델 이름이며 과제 정답 Clean 파일을 뜻하지 않습니다.
- **GAP Predictor / PostNet**: [원 저자 구현](https://github.com/Xiaobin-Rong/gap-urgenet), [공개 가중치](https://huggingface.co/Xiaobin-Rong/gap-urgenet). 두 공개 가중치의 SHA-256과 실제 경로는 `assets38005/manifest.json`에 기록했습니다. 네트워크 정의를 유지하고 ESPnet 기반 클래스·PReLU 조회와 내부 iSTFT 길이 처리만 독립 실행용으로 연결합니다.
- **TF-LoCoformer DNS**: [공식 구현](https://github.com/merlresearch/tf-locoformer/tree/7a615460d347ff7334a13dbb831d16280da72cdc). 고정 DNS 체크포인트와 설정으로 추론합니다. RoPE 호환성을 위해 별도로 묶은 `rotary-embedding-torch 0.6.1`, `beartype 0.22.8`의 고지는 `licenses38005/`에 포함했습니다.
- **URGENT25 TFGridNetV3**: [공개 가중치](https://huggingface.co/kohei0209/tfgridnet_urgent25/tree/daad000927daa131e7692376a71c8144bcbfa6f8), revision `daad000927daa131e7692376a71c8144bcbfa6f8`. 네트워크는 보존하고 native torch complex와 기반 클래스·활성함수 조회를 연결합니다. 구현 출처는 `runtime_sources/external/TFGridNetUrgent25/source.json`에 기록했습니다.
- **자체 Noisy 추가학습 가중치**: R11 학생 모델과 R65 제한 이득 모델. 제공 Train Noisy 및 그 신경망 추정치로 학습한 가중치를 사용합니다. 원래 학습 설정·데이터 제한·출처는 각각 `runtime_sources/noisy_adaptation_r11/`, `runtime_sources/noisy_adaptation_r65/`의 manifest에 보존했습니다. 제공 Clean은 사용하지 않았습니다.
- **고정 참조 자료**: 수업에서 배포한 Train Noisy 1,296개, 그 모델 추정 잡음·음성, Train 잡음 검색용 메타데이터 세 필드만 묶었습니다. 제공 Clean 및 Validation 원본·처리본은 참조 ZIP에 포함하지 않았습니다.

실행 자산과 참조 ZIP은 버전별 SHA-256으로 확인합니다. 새 입력 처리에는 과거 Validation 처리 WAV나 파일별 점수표를 읽지 않습니다. 과거 실험 출력은 현재 main에 포함하지 않습니다.

## 선택 모델3.8382 추가 구성

- 추가 native2개는 위 GAP/TFGridNet의 Noisy-only native 추론과 외부 녹음 자료 추가학습 가중치입니다. 마지막3개 블록과 재구성만 추가학습하고 나머지는 고정했습니다. 원본 과제 Clean은 학습에 쓰지 않았습니다.
- 외부 학습/개발 음성: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, CC-BY4.0. 자체18언어144녹음/288잡음 장면, 이전 외부 영어 재생32개와 identity18개를 이용했습니다.
- 환경 잡음: [ESC-50](https://github.com/karolpiczak/ESC-50), 학술 비상업 CC-BY-NC3.0 및 각 클립 메타데이터의 조건. 학습/개발/새 평가의 녹음 출처를 분리하고 잔향·장치 응답을 적용했습니다.
- 외부 영어 재생 자료는 기존 선택 head의 VoiceBank/LibriSpeech 외부 학습 범위에 한정합니다. 외부 Clean은 학습에 허용된 데이터이며 과제 Clean과 다릅니다.
- 독립 평가32개: 새 FLEURS 녹음24개(24언어)와 [MS-SNSD](https://github.com/microsoft/MS-SNSD)의 새 녹음8개. MS-SNSD의 음성·잡음별 출처/라이선스는 원 저장소 README/라이선스를 따릅니다. 그중 잡음원3개는 이전 평가와 재사용했음을 명시합니다. 이 평가 음성은 추가학습에 사용하지 않았습니다.
- 공개 사전학습 데이터와의 중복 및 화자 분리는 확정할 수 없습니다. 자체 추가학습에 없던6언어 평가를 전체 공개 모델의 미학습 언어 평가로 표현하지 않습니다.
- 실제 추가 가중치와 고정 설정의 버전은 `assets38382/manifest.json`, 주요 학습 설정은 `assets38382/learning_metadata.json`에 기록했습니다.
