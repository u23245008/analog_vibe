# 외부 구현과 모델 출처

- **GAP-URGENet Predictor**의 공개 모델로 초기화한 팀 가중치를 사용합니다. ESPnet 활성함수 연결과 iSTFT 길이 처리만 독립 실행용으로 맞췄습니다. 공개 원본 체크포인트의 SHA-256은 `1e58c270c12ab953e4df32a34e4b580f780d016bee9bf5580684d6c982f77866`입니다. [구현](https://github.com/Xiaobin-Rong/gap-urgenet) · [공개 모델](https://huggingface.co/Xiaobin-Rong/gap-urgenet)
- **ZipEnhancer**는 ModelScope의 16 kHz 공개 멀티로스 체크포인트를 고정해 사용합니다. ModelScope 구현 리비전 `987d79f0029f6438197a8093a406848467336dfd`의 추론 코어와 레이어를 포함합니다. [공개 모델](https://modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base) · [구현 리비전](https://github.com/modelscope/modelscope/tree/987d79f0029f6438197a8093a406848467336dfd/modelscope/models/audio/ans)
- **MP-SENet DNS**는 공개 체크포인트를 HF 보정의 기준 모델로 사용합니다. 리비전 `89932cfe90d1dacb8e170e4a331d762462c21792`의 모델과 팀이 학습한 디코더 차이를 함께 적용합니다. [공개 구현과 가중치](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792)
- **주파수 대비 후처리**는 PCS 계열의 주파수 가중치를 참고하고 출력 RMS를 유지합니다. [PCS 공개 구현](https://github.com/RoyChao19477/PCS)
- **학습 자료**의 사용 범위는 [README](README.md)에 있습니다. [FLEURS](https://huggingface.co/datasets/google/fleurs) · [EARS](https://github.com/facebookresearch/ears_dataset) · [VoiceBank-DEMAND](https://datashare.ed.ac.uk/handle/10283/2791) · [ESC-50](https://github.com/karolpiczak/ESC-50) · [DEMAND](https://zenodo.org/records/1227121)

원 구현의 저작권 고지와 라이선스 사본은 `licenses/`에 있습니다. 제출 가중치와 설정의 고정 해시는 `models/manifest.json`에서 확인할 수 있습니다.
