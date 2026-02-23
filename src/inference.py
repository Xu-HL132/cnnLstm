import torch
import librosa
import numpy as np
import json
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from model import LungSoundCNN_LSTM
from preprocess import preprocess_pipeline
from config import *


class LungSoundPredictor:
    def __init__(self, model_path=None):
        self.device = torch.device("cpu")  # 云端默认CPU
        self.model = LungSoundCNN_LSTM(num_classes=NUM_CLASSES)

        if model_path is None:
            model_path = os.path.join(WEIGHTS_DIR, 'best_model.pth')

        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print("模型加载成功")
        else:
            print(f"警告: 未找到模型权重文件: {model_path}，请先训练！")

        self.model.to(self.device)
        self.model.eval()

    def predict(self, audio_path):
        """
        对外暴露的预测接口
        输入: 音频文件路径
        输出: JSON字符串
        """
        if not os.path.exists(audio_path):
            return json.dumps({"error": f"File not found: {audio_path}"})

        try:
            # 1. 加载音频
            y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

            # 2. 滑窗切片（与训练一致，50%重叠）
            # 对每个片段分别推理，最终对所有片段的概率取平均
            hop = INPUT_LEN // 2
            segments = []

            start = 0
            while start + INPUT_LEN <= len(y):
                segments.append(y[start:start + INPUT_LEN])
                start += hop

            # 音频不足5秒时补零取一段
            if len(segments) == 0:
                segment = np.pad(y, (0, INPUT_LEN - len(y)), 'constant')
                segments.append(segment)

            # 3. 对每个片段预处理并推理，累加概率
            all_probs = np.zeros(NUM_CLASSES, dtype=np.float32)

            with torch.no_grad():
                for seg in segments:
                    input_tensor = preprocess_pipeline(seg)
                    input_tensor = torch.from_numpy(input_tensor).unsqueeze(0)  # [1, 1, 20000]
                    output = self.model(input_tensor.to(self.device))
                    probs = torch.nn.functional.softmax(output, dim=1)
                    all_probs += probs[0].cpu().numpy()

            # 4. 平均概率，取最高类别
            all_probs /= len(segments)
            class_idx = int(np.argmax(all_probs))
            class_name = ID_TO_CLASS[class_idx]

            result = {
                "file": os.path.basename(audio_path),
                "diagnosis": class_name,
                "confidence": f"{all_probs[class_idx]:.4f}",
                "segments_used": len(segments),
                "all_probs": {
                    ID_TO_CLASS[i]: f"{all_probs[i]:.4f}"
                    for i in range(NUM_CLASSES)
                }
            }
            return json.dumps(result, ensure_ascii=False, indent=2)


        except Exception as e:

            import traceback

            return json.dumps({"error": str(e), "traceback": traceback.format_exc()})


# --- 本地测试 ---
if __name__ == "__main__":
    predictor = LungSoundPredictor()
    # 修复：使用config中正确的AUDIO_DIR变量
    # test_file = os.path.join(AUDIO_DIR, os.listdir(AUDIO_DIR)[0])
    test_file = os.path.join(AUDIO_DIR, [f for f in os.listdir(AUDIO_DIR) if f.endswith('.wav')][0])
    print(predictor.predict(test_file))