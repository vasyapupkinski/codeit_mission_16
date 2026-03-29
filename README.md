# 고성능 모델 최적화 및 크로스 플랫폼 추론 아키텍처
> **Mission 16: Model Optimization - Static PTQ, ONNX, Node.js Inference**

본 프로젝트는 PyTorch로 학습된 MNIST CNN 모델을 **정적 양자화(Static PTQ)** 기술을 활용해 최적화하고, **ONNX Runtime**을 통해 Python과 JavaScript 환경 모두에서 압도적인 추론 성능을 달성한 엔지니어링 사례 미션 실습입니다.

---

## 저장소 구조 및 기술 스택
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

## 고도화된 최적화 전술 (Engineering)

### 1. Static Post-Training Quantization (Static PTQ)
단순히 가중치만 줄이는 동적 양자화와 달리, **칼리브레이션(Calibration)** 단계를 통해 활성화 값(Activation)의 범위까지 8비트 정수로 고정했습니다. 
*   **Layer Fusion**: `Conv2d + BatchNorm2d + ReLU` 레이어를 하나로 병합하여 연산량을 줄이고 양자화 오차를 최소화했습니다.
*   **Optimization Engine**: Intel/AMD CPU에 최적화된 **`fbgemm`** 백엔드를 사용하여 연산 효율을 극대화했습니다.

### 2. ONNX (Open Neural Network Exchange) 변환
*   특정 프레임워크(PyTorch)에 종속되지 않는 범용 모델 포맷으로 변환하여, 모바일이나 브라우저 환경에서도 즉각적인 배포가 가능하도록 설계했습니다.
*   **Dynamic Batch Size**: `['batch_size', 1, 28, 28]` 설정을 통해 가변적인 입력량에 유연하게 대응합니다.

### 3. Cross-Language Inference (Python to Node.js)
*   AI 연구(Python)와 서비스 서빙(JavaScript)의 언어 장벽을 극복했습니다.
*   **Preprocessing Consistency**: JavaScript의 `Jimp` 라이브러리를 사용해 PyTorch와 동일한 정규화(`mean=0.1307, std=0.3081`) 로직을 재현하여 추론 결과의 일관성을 확보했습니다.

---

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
