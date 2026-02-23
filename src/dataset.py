import os
import pandas as pd
import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from config import *
from preprocess import preprocess_pipeline


class ICBHIDataset(Dataset):
    def __init__(self, mode='train', split_ratio=0.8, oversample=True):
        self.data = []
        self.labels = []

        if not os.path.exists(DIAG_FILE_PATH):
            raise FileNotFoundError(f"找不到文件: {DIAG_FILE_PATH}")

        df = pd.read_csv(DIAG_FILE_PATH, names=['pid', 'diagnosis'])

        if not os.path.exists(AUDIO_DIR):
            raise FileNotFoundError(f"找不到音频文件夹: {AUDIO_DIR}")

        files = [f for f in os.listdir(AUDIO_DIR) if f.endswith('.wav')]
        print(f"正在加载数据 ({mode})... 源文件数: {len(files)}")

        all_segments = []
        all_segment_labels = []

        for f in tqdm(files, desc="处理音频"):
            try:
                pid = int(f.split('_')[0])
                diagnosis_row = df[df['pid'] == pid]
                if diagnosis_row.empty:
                    continue
                diagnosis = diagnosis_row['diagnosis'].values[0]

                if diagnosis not in CLASS_MAP:
                    continue

                label = CLASS_MAP[diagnosis]
                file_path = os.path.join(AUDIO_DIR, f)

                y, _ = librosa.load(file_path, sr=SAMPLE_RATE)

                # 对较长音频多切片段，同时对短音频也滑窗增加覆盖
                num_segments = max(1, int(len(y) / INPUT_LEN))
                # 额外：用50%重叠滑窗再切一遍，增加少数类样本
                hop = INPUT_LEN // 2
                start = 0
                while start + INPUT_LEN <= len(y):
                    segment = y[start:start + INPUT_LEN]
                    all_segments.append(segment)
                    all_segment_labels.append(label)
                    start += hop

                # 如果滑窗没切到任何片段（音频太短），至少补零取一段
                if start == 0:
                    segment = y[:INPUT_LEN]
                    if len(segment) < INPUT_LEN:
                        segment = np.pad(segment, (0, INPUT_LEN - len(segment)), 'constant')
                    all_segments.append(segment)
                    all_segment_labels.append(label)

            except Exception as e:
                print(f"跳过文件 {f}: {e}")
                continue

        total_samples = len(all_segments)
        if total_samples == 0:
            raise ValueError("未加载到任何数据，请检查路径或类别映射！")

        print(f"滑窗后总segment数: {total_samples}")

        # segment-level划分（复现论文方式）
        indices = np.arange(total_samples)
        np.random.seed(42)
        np.random.shuffle(indices)

        split_idx = int(total_samples * split_ratio)
        if mode == 'train':
            idx_list = indices[:split_idx]
        else:
            idx_list = indices[split_idx:]
            self.data = [all_segments[i] for i in idx_list]
            self.labels = [all_segment_labels[i] for i in idx_list]
            print(f"数据集准备完成: {mode}集样本数: {len(self.data)}")
            return

        # 训练集：对少数类过采样至与最多数类一致
        raw_data = [all_segments[i] for i in idx_list]
        raw_labels = [all_segment_labels[i] for i in idx_list]

        if oversample:
            counts = np.bincount(raw_labels, minlength=NUM_CLASSES)
            max_count = counts.max()
            print(f"过采样前各类数量: {counts}")

            balanced_data = []
            balanced_labels = []
            np.random.seed(123)
            for cls in range(NUM_CLASSES):
                cls_indices = [i for i, l in enumerate(raw_labels) if l == cls]
                if len(cls_indices) == 0:
                    continue
                # 重复采样到max_count
                repeat_times = max_count // len(cls_indices) + 1
                cls_indices_aug = (cls_indices * repeat_times)[:max_count]
                for i in cls_indices_aug:
                    balanced_data.append(raw_data[i])
                    balanced_labels.append(raw_labels[i])

            # 打散
            perm = np.random.permutation(len(balanced_data))
            self.data = [balanced_data[i] for i in perm]
            self.labels = [balanced_labels[i] for i in perm]
            counts_after = np.bincount(self.labels, minlength=NUM_CLASSES)
            print(f"过采样后各类数量: {counts_after}")
        else:
            self.data = raw_data
            self.labels = raw_labels

        print(f"数据集准备完成: {mode}集样本数: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        raw_audio = self.data[idx]
        processed_audio = preprocess_pipeline(raw_audio)
        return torch.from_numpy(processed_audio), self.labels[idx]