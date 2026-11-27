# 외부 모델과 구현 출처

선택한 추론의 외부 가중치는 `model_manifest.json`의 고정 버전과 SHA-256으로 확인합니다. 외부 사전학습 데이터와 제공된 과제 Clean을 구분합니다. 외부 가중치를 직접 새로 학습한 것처럼 표시하지 않습니다.

| 구성 요소 | 출처 | 라이선스/비고 |
|---|---|---|
| ZipEnhancer | [ModelScope 모델](https://modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base), [구현](https://github.com/modelscope/modelscope/tree/987d79f0029f6438197a8093a406848467336dfd/modelscope/models/audio/ans) | Apache-2.0. 추론 코어에서 ModelScope 레지스트리 래퍼만 제외했습니다. |
| MossFormerGAN-SE-16K | [가중치](https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K), [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio/tree/6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61) | Apache-2.0. 공개 체크포인트의 옵티마이저만 제거했고 모델 텐서는 변경하지 않았습니다. vendored 패키지 초기화에서 사용하지 않는 CLI/레지스트리 래퍼를 제외했습니다. |
| MP-SENet DNS | [원 저자 구현 및 가중치](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792) | MIT, copyright Yexin Lu. 기본 추론에 쓰이지 않는 평가/그림 보조 코드를 vendored 추론 사본에서 제외했습니다. |
| DPDFNet-8 | [구현](https://github.com/ceva-ip/DPDFNet), [가중치](https://huggingface.co/Ceva-IP/DPDFNet/tree/dd6818d00f50c836fed43a6243ebe49116de5964) | Apache-2.0. `dpdfnet==0.6.0`, ONNX Runtime CPU 백엔드. |
| PCS 계열 후처리 | [SEMamba의 PCS400](https://github.com/RoyChao19477/SEMamba/blob/main/models/pcs400.py), [PCS](https://github.com/RoyChao19477/PCS) | 공개 주파수 가중치를 참고하되 강도를 0.25로 낮추고 RMS 유지 규칙을 적용했습니다. |

Apache-2.0 전문은 `external/licenses/Apache-2.0.txt`, MP-SENet의 MIT 고지는 `external/MP-SENet/LICENSE`에 포함했습니다. 원 저자 파일의 저작권 고지를 보존했습니다.

## 선택되지 않은 연구 방법

- [SEMamba](https://github.com/RoyChao19477/SEMamba): 공개 VD 체크포인트. CUDA 전용 scan을 CPU/GPU 호환 경로로 바꿔 시험했습니다.
- [Microsoft DNSMOS](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS), [TorchAudio SQUIM](https://docs.pytorch.org/audio/stable/tutorials/squim_tutorial.html): 정답 없는 품질 추정 및 후보 선택 실험. 실제 PESQ 채점으로 대체하지 않았습니다.
- [Silero VAD](https://github.com/snakers4/silero-vad): Noisy/처리 결과만으로 음성 구간 보호를 시험했습니다.
- Tzinis et al., 2022, [RemixIT](https://doi.org/10.1109/JSTSP.2022.3200911): Noisy에서 추정한 음성과 잡음을 재혼합하는 자기학습 아이디어. 완전한 원 논문 재현이 아닌, 고정 앙상블 교사를 사용한 1단계 변형입니다.
- Cornell & Maciejewski, 2026, [SNOAR](https://arxiv.org/abs/2610.20863): 잔여 잡음 투영 제거 및 관측 신호 일부 복원 아이디어. 별도 후처리와 보수적 학습 목표 보정으로 시험했습니다.
- Siuzdak, 2023, [Vocos](https://github.com/gemelo-ai/vocos), [mel-24khz 가중치](https://huggingface.co/charactr/vocos-mel-24khz): MIT. 재합성은 PESQ가 하락해 선택하지 않았습니다.

각 연구 방법의 정확한 다운로드 버전과 해시는 `research/provenance/`의 기록을 함께 확인합니다. 공개된 연구 구현과 과제에서 제공한 모범답안 코드는 별개입니다.
