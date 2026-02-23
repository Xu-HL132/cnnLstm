import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from dataset import ICBHIDataset
from model import LungSoundCNN_LSTM
from config import *

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = ICBHIDataset(mode='train', oversample=True)
    test_dataset  = ICBHIDataset(mode='test',  oversample=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)

    model = LungSoundCNN_LSTM(num_classes=NUM_CLASSES).to(device)

    # 训练集已经过采样均衡，直接用普通CrossEntropy即可
    # 不再依赖数据集分布计算权重，避免测试集分布干扰
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_acc = 0.0
    if not os.path.exists(WEIGHTS_DIR):
        os.makedirs(WEIGHTS_DIR)

    for epoch in range(EPOCHS):
        # ---- 训练 ----
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()

        # ---- 验证 ----
        model.eval()
        correct = 0
        total = 0
        class_correct = np.zeros(NUM_CLASSES)
        class_total   = np.zeros(NUM_CLASSES)

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total   += labels.size(0)
                correct += (predicted == labels).sum().item()
                for i in range(NUM_CLASSES):
                    mask = (labels == i)
                    class_correct[i] += ((predicted == labels) & mask).sum().item()
                    class_total[i]   += mask.sum().item()

        acc = 100 * correct / total

        # 同时计算宏平均精度（各类精度的算术平均，不受样本数量影响）
        per_class_acc = [
            100 * class_correct[i] / max(class_total[i], 1)
            for i in range(NUM_CLASSES)
        ]
        macro_acc = np.mean(per_class_acc)

        class_acc_str = "  ".join(
            f"{ID_TO_CLASS[i]}:{per_class_acc[i]:.1f}%"
            for i in range(NUM_CLASSES)
        )
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] "
              f"Loss:{running_loss/len(train_loader):.4f}  "
              f"Overall:{acc:.2f}%  Macro:{macro_acc:.2f}%  "
              f"[{class_acc_str}]")

        # 用宏平均精度保存模型，避免只靠COPD刷分
        if macro_acc > best_acc:
            best_acc = macro_acc
            torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, 'best_model.pth'))
            print(f"  >>> 模型已保存 (best_macro_acc={best_acc:.2f}%)")

    print(f"\n训练完成！最佳宏平均精度: {best_acc:.2f}%")


if __name__ == '__main__':
    train()