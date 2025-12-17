import torch
import torch.nn as nn
import torch.optim as optim
from dataset import MelDataset  #MelDataset 类定义在 dataset.py 中
import glob
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # 引入评估指标
from models.teacher_model import TeacherResNet18
from datetime import datetime
from tqdm import tqdm
import sys
from torch.optim.lr_scheduler import CosineAnnealingLR
# --- 定义评估函数 (该函数可在全局定义) ---
# 但在 __main__ 块内调用时，它会使用 __main__ 块中定义的 criterion。
def evaluate_model(model, data_loader, device, num_classes, criterion):
    """评估模型并返回损失、ACC、F1 和 AUC"""
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probs = []

    val_loop = tqdm(data_loader,
                    desc="Validation",
                    leave=False,
                    # 确保在非标准终端中输出不混乱
                    file=sys.stdout)

    with torch.no_grad():
        for inputs, labels in val_loop:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs, _ = model(inputs)
            loss = criterion(outputs, labels)  # 使用传入的 criterion
            running_loss += loss.item() * inputs.size(0)

            # 收集标签、预测和概率
            _, predicted = torch.max(outputs.data, 1)

            # 使用 softmax 得到概率 (AUC需要)
            probs = torch.softmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            val_loop.set_postfix(v_loss=f"{loss.item():.4f}")

    total_samples = len(data_loader.dataset)
    epoch_loss = running_loss / total_samples

    # 计算指标
    acc = accuracy_score(all_labels, all_predictions)
    # average='weighted' 适用于多分类，且类别不均衡的情况
    f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)  # 添加 zero_division=0 避免警告

    # AUC计算:
    try:
        # 如果只有一类标签，AUC计算会失败
        auc = roc_auc_score(
            all_labels,
            np.array(all_probs),
            multi_class='ovr',
            average='weighted'
        )
    except ValueError:
        auc = 0.0

    return epoch_loss, acc, f1, auc

def load_data_from_folders(data_type):
    """
    根据 data_type (train/val/test) 从新的文件夹结构中加载文件路径和标签。
    """
    data_path = f"{base_path}/{data_type}"
    file_paths = []
    labels = []
    for class_dir, label in class_folders.items():
        # 使用 glob 匹配指定类别文件夹下的所有 .jpg 文件
        pattern = f"{data_path}/{class_dir}/*.jpg"
        files = glob.glob(pattern)
        file_paths.extend(files)
        labels.extend([label] * len(files))
    return MelDataset(file_paths, labels)

# --- 主执行逻辑 ---
if __name__ == '__main__':
    now = datetime.now()
    timestamp = now.strftime("%Y_%m_%d_%H_%M")
    model_save_path = f'./teacher_result/best_teacher_model_{timestamp}.pth'
    print(f"Model will be saved to: {model_save_path}")
    # --- 路径和数据加载 ---
    base_path = "D:/DataSets/ShipEar_Mel/datasets"
    class_folders = {
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
    }

    train_dataset = load_data_from_folders("train")
    val_dataset = load_data_from_folders("val")
    test_dataset = load_data_from_folders("test")

    print(f"Train size: {len(train_dataset)}")
    print(f"Validation size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")

    batch_size = 16
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # --- 模型配置 ---
    num_classes = 5
    num_epochs = 30
    teacher_model = TeacherResNet18(num_classes=num_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_model = teacher_model.to(device)

    criterion = nn.CrossEntropyLoss()  # 损失函数定义
    optimizer = optim.AdamW(teacher_model.parameters(), lr=0.001)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    # --- 训练和验证循环 ---

    best_val_acc = 0.0
    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        teacher_model.train()
        running_loss = 0.0

        train_loop = tqdm(train_loader,
                          desc=f"Epoch {epoch + 1}/{num_epochs} (Train)",
                          leave=False,
                          file=sys.stdout
                          )

        for inputs, labels in train_loop:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs, _ = teacher_model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

            train_loop.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = running_loss / len(train_dataset)

        # --- 验证阶段 ---
        val_loss, val_acc, val_f1, val_auc = evaluate_model(
            teacher_model, val_loader, device, num_classes, criterion  # 传入 criterion
        )
        scheduler.step()

        print(f"Epoch [{epoch + 1}/{num_epochs}], "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val ACC: {val_acc:.4f}, "
              f"Val F1: {val_f1:.4f}, "
              f"Val AUC: {val_auc:.4f}")

        # 保存最佳模型 (根据 F1 Score)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(teacher_model.state_dict(), model_save_path)
            print(f">>> Saved best model (ACC Score improved) to {model_save_path} <<<")

    # --- 最终测试阶段 ---
    print("\n--- 训练完成，开始最终测试 ---")

    # 加载最佳模型
    try:
        teacher_model.load_state_dict(torch.load(model_save_path))
    except FileNotFoundError:
        print("Warning: best_teacher_model.pth not found. Using the model from the last epoch for testing.")

    test_loss, test_acc, test_f1, test_auc = evaluate_model(
        teacher_model, test_loader, device, num_classes, criterion  # 传入 criterion
    )

    print("\n--- 最终评估结果 ---")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test ACC: {test_acc:.4f}")
    print(f"Test F1 Score: {test_f1:.4f}")
    print(f"Test AUC: {test_auc:.4f}")