import torch
import torch.nn as nn


class LungSoundCNN_LSTM(nn.Module):
    def __init__(self, num_classes=4):
        super(LungSoundCNN_LSTM, self).__init__()

        # --- 1D CNN 部分 ---
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=32, stride=1, padding=16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 16, kernel_size=32, stride=1, padding=16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(16, 16, kernel_size=32, stride=1, padding=16),
            nn.BatchNorm1d(16),
            nn.ReLU()
        )

        # 序列从20000压缩到625
        self.pool = nn.MaxPool1d(kernel_size=16, stride=16)

        # --- Bi-LSTM 部分 ---
        self.lstm = nn.LSTM(input_size=16, hidden_size=100,
                            num_layers=1, batch_first=True, bidirectional=True)

        self.lstm_dropout = nn.Dropout(0.2)

        # --- Classification ---
        # 全局平均池化：对所有时间步取平均，比只取最后一步更稳定
        self.fc = nn.Linear(200, num_classes)

    def forward(self, x):
        # Input: [Batch, 1, 20000]

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.pool(x)        # [Batch, 16, 625]

        x = x.permute(0, 2, 1)  # [Batch, 625, 16]

        out, _ = self.lstm(x)   # [Batch, 625, 200]

        # 全局平均池化：对所有时间步取均值，捕获整段音频的综合特征
        feat = out.mean(dim=1)  # [Batch, 200]
        feat = self.lstm_dropout(feat)

        return self.fc(feat)