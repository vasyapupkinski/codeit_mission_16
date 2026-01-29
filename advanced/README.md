# Mission 16 심화: JavaScript ONNX 추론

## 프로젝트 개요
MNIST CNN 모델(`.onnx`)을 JavaScript(Node.js) 환경에서 실행합니다.

## 사용 언어 및 라이브러리
- **언어**: JavaScript (Node.js)
- **ONNX Runtime**: `onnxruntime-node`
- **이미지 처리**: `jimp`

## 실행 방법
```bash
npm install
node inference.js
```

## 파일 구조
```
advanced/
├── README.md          # 이 파일
├── inference.js       # 추론 코드
├── package.json       # Node.js 패키지 설정
├── 예측 결과를 출력한 화면 캡쳐 이미지.png
└── node_modules/      # 설치된 라이브러리 (npm install 후 생성)
```

> **참고**: 추론 대상 이미지는 상위 폴더의 `mission16_target_images/`에 위치합니다.

## 추론 결과

| 이미지 | 예측 숫자 |
|:---:|:---:|
| image1.png | **8** |
| image2.png | **3** |
| image3.png | **2** |

모든 이미지가 Python 환경과 동일하게 정확히 분류되었습니다.
