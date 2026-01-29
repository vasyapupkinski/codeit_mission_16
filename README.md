# Mission 16: 모델 변환 및 크로스 언어 추론

## 프로젝트 개요
PyTorch로 MNIST CNN 모델을 학습하고, 3가지 포맷(`.pth`, 양자화 `.pth`, `.onnx`)으로 변환합니다.  
심화 미션으로 JavaScript(Node.js)에서 ONNX 모델 추론을 구현합니다.

## 폴더 구조
```
미션16_{5팀}_{이승완}/
├── modeling.ipynb                  # 모델 학습 + 양자화 + ONNX 변환
├── inference.ipynb                 # Python ONNX 추론 검증 검사
├── mission16_summary_report.md     # 요약 보고서 (본 파일의 상세 버전)
├── mission_16_mnist_fp32.pth       # FP32 원본 모델
├── mission_16_mnist_quantized.pth  # INT8 양자화 모델
├── mission_16_mnist_fp32.onnx      # FP32 ONNX 모델
├── mission_16_mnist_quantized.onnx # INT8 ONNX 모델 (추론용)
├── mission16_target_images/        # 추론 대상 이미지 (3장)
├── 추출된 모델들과 용량을 한 번에 확인할 수 있는 이미지 캡쳐.png
│
└── advanced/                       # 심화 미션 (JavaScript)
    ├── README.md
    ├── inference.js
    ├── package.json
    └── 예측 결과를 출력한 화면 캡쳐 이미지.png
```

## 실행 방법

### 기본 미션 (Python)
```bash
# Jupyter Notebook에서 순서대로 실행
1. modeling.ipynb   # 학습 → 양자화 → ONNX 변환
2. inference.ipynb  # ONNX 모델 검증
```

### 심화 미션 (JavaScript)
```bash
cd advanced
npm install
node inference.js
```

## 성능 결과

### 모델 정확도
| 모델 | 정확도 |
|:---|:---:|
| FP32 원본 | 98.85% |
| INT8 양자화 ONNX | 98.89% |

### 추론 속도 (CPU)
| 환경 | 평균 지연 시간 | 속도 향상 |
|:---|:---:|:---:|
| PyTorch (FP32) | 0.53 ms | - |
| ONNX Runtime (INT8) | 0.05 ms | **9.65x 빠름** |

### JavaScript 추론 결과
| 이미지 | 예측 숫자 |
|:---:|:---:|
| image1.png | 8 |
| image2.png | 3 |
| image3.png | 2 |

## 요구 패키지

### Python
- torch, torchvision
- onnx, onnxruntime

### Node.js
- onnxruntime-node
- jimp
