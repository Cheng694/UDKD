import torch
import sys
from tqdm import tqdm
import glob
from dataset import MelDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # 引入评估指标\
import numpy as np
from torch.utils.data import DataLoader, random_split


def evaluate_model(model, data_loader, device, num_classes, criterion):
    """评估模型并返回损失、ACC、F1 和 AUC"""
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probs = []

    # **** 核心修改：在验证阶段使用 tqdm ****
    val_loop = tqdm(data_loader,
                    desc="Validation",
                    leave=False,
                    # 确保在非标准终端中输出不混乱
                    file=sys.stdout)

    with torch.no_grad():
        for inputs, labels in val_loop:  # 迭代包装后的 val_loop
            inputs = inputs.to(device)
            labels = labels.to(device)

            # 修正点：只解包并使用 logits，忽略特征列表
            outputs, _ = model(inputs)

            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)

            _, predicted = torch.max(outputs.data, 1)
            probs = torch.softmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            # 实时更新验证损失
            val_loop.set_postfix(v_loss=f"{loss.item():.4f}")

    total_samples = len(data_loader.dataset)
    epoch_loss = running_loss / total_samples

    # ... (后续指标计算代码不变，保持与您原代码一致) ...
    acc = accuracy_score(all_labels, all_predictions)
    f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
    try:
        auc = roc_auc_score(
            all_labels,
            np.array(all_probs),
            multi_class='ovr',
            average='weighted'
        )
    except ValueError:
        auc = 0.0

    return epoch_loss, acc, f1, auc

# --- 加载预训练权重示例 ---
def load_teacher_weights(model, path_to_pth):
    """
    加载您自己的预训练权重文件 (.pth)。
    """
    try:
        # 加载整个 state_dict
        state_dict = torch.load(path_to_pth)
        new_state_dict = {}
        print("💡 正在为权重文件中的所有键添加 'resnet.' 前缀...")
        for k, v in state_dict.items():
            new_key = "resnet." + k
            new_state_dict[new_key] = v
        keys_to_delete = ['resnet.fc.weight', 'resnet.fc.bias']
        for key in keys_to_delete:
            if key in new_state_dict:
                del new_state_dict[key]
                print(f"   - 已移除键 '{key}' (形状不匹配)。")
        print(f"✅ 教师模型权重已从 '{path_to_pth}' 加载成功。")
        model.load_state_dict(new_state_dict, strict=False)

        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        print("❄️ 教师模型所有参数已冻结，并设置为评估模式 (model.eval())。")
    except Exception as e:
        print(f"❌ 教师模型权重加载失败。请检查文件路径和 state_dict 结构是否匹配。错误: {e}")



def split_dataset(folders, batch_size, num_workers):
    file_paths = []
    labels = []
    for folder_pattern, label in folders.items():
        files = glob.glob(folder_pattern)
        file_paths.extend(files)
        labels.extend([label] * len(files))
    print(f"Total files: {len(file_paths)}")
    dataset = MelDataset(file_paths, labels)

    # --- 数据集划分 (70% 训练, 10% 验证, 20% 测试) ---
    total_size = len(dataset)
    train_size = int(0.70 * total_size)
    val_size = int(0.10 * total_size)
    test_size = total_size - train_size - val_size

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    np.random.seed(42)

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    print(f"Train size: {len(train_dataset)}")
    print(f"Validation size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")


    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, train_dataset


def load_data_from_folders(data_type, base_path, class_folders):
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