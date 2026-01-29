const ort = require('onnxruntime-node');
const Jimp = require('jimp');
const path = require('path');
const fs = require('fs');

// 모델 경로: 상위 폴더의 양자화된 ONNX 모델 활용
const MODEL_PATH = path.join(__dirname, '..', 'mission_16_mnist_quantized.onnx');
const IMAGE_DIR = path.join(__dirname, '..', 'mission16_target_images');

/**
 * 이미지 전처리 함수
 * 1. 28x28 리사이즈
 * 2. 그레이스케일 변환
 * 3. 정규화 (PyTorch MNIST 표준치: mean=0.1307, std=0.3081)
 */
async function preprocess(imagePath) {
    const image = await Jimp.read(imagePath);
    image.resize(28, 28).grayscale();

    const float32Data = new Float32Array(28 * 28);
    for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
            const index = (y * 28) + x;
            const pixel = Jimp.intToRGBA(image.getPixelColor(x, y));
            // Jimp grayscale 후에는 R, G, B 값이 동일함. 0~1 범위로 정규화 후 표준화 적용.
            float32Data[index] = (pixel.r / 255.0 - 0.1307) / 0.3081;
        }
    }
    return float32Data;
}

async function runInference() {
    try {
        console.log("=== Mission 16: JavaScript ONNX Inference ===");
        console.log(`Loading model from: ${MODEL_PATH}`);

        // 1. 세션 생성
        const session = await ort.InferenceSession.create(MODEL_PATH);
        console.log("Model loaded successfully.\n");

        if (!fs.existsSync(IMAGE_DIR)) {
            console.error(`Error: Directory ${IMAGE_DIR} not found.`);
            return;
        }

        const images = fs.readdirSync(IMAGE_DIR).filter(f => f.endsWith('.png')).sort();

        if (images.length === 0) {
            console.log("No images found in target_images directory.");
            return;
        }

        // 2. 이미지별 추론 수행
        for (const imageName of images) {
            const imagePath = path.join(IMAGE_DIR, imageName);
            const inputData = await preprocess(imagePath);

            // 텐서 생성 (Shape: [1, 1, 28, 28])
            const tensor = new ort.Tensor('float32', inputData, [1, 1, 28, 28]);
            const feeds = { input: tensor };

            // 추론 실행
            const results = await session.run(feeds);
            const output = results.output.data;

            // 결과 해석 (Softmax 결과 중 최대값의 인덱스)
            let maxIdx = 0;
            let maxVal = output[0];
            for (let i = 1; i < output.length; i++) {
                if (output[i] > maxVal) {
                    maxVal = output[i];
                    maxIdx = i;
                }
            }

            console.log(`[Result] Image: ${imageName} | Predicted Number: ${maxIdx}`);
        }
        console.log("\nInference complete.");

    } catch (e) {
        console.error("Inference failed:", e);
    }
}

runInference();
