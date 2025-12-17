import glob
import os
import random
import shutil
from sklearn.model_selection import train_test_split

# --- 配置 ---
random.seed(42)  # 确保划分结果可重现

folders = {
    "D:/DataSets/ShipEar_Mel/A/*.jpg": 'A',
    "D:/DataSets/ShipEar_Mel/B/*.jpg": 'B',
    "D:/DataSets/ShipEar_Mel/C/*.jpg": 'C',
    "D:/DataSets/ShipEar_Mel/D/*.jpg": 'D',
    "D:/DataSets/ShipEar_Mel/E/*.jpg": 'E',
}

# 目标输出根目录
OUTPUT_ROOT = 'D:Datasets/ShipEar_Mel/datasets'
TRAIN_DIR = os.path.join(OUTPUT_ROOT, 'train')
VAL_DIR = os.path.join(OUTPUT_ROOT, 'val')
TEST_DIR = os.path.join(OUTPUT_ROOT, 'test')


# 清理并创建目标文件夹结构
def setup_output_directories():
    if os.path.exists(OUTPUT_ROOT):
        # 警告：此操作会删除旧的输出文件夹
        print(f"删除旧的输出文件夹: {OUTPUT_ROOT}")
        shutil.rmtree(OUTPUT_ROOT)

    # 创建 train, val, test 及其子类别文件夹
    for base_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        for label in folders.values():
            os.makedirs(os.path.join(base_dir, str(label)), exist_ok=True)
    print("目标文件夹结构创建完成。")


# 执行文件夹设置
setup_output_directories()

# --- 1. 划分文件路径 ---

for folder_path_pattern, label in folders.items():
    all_files = glob.glob(folder_path_pattern)

    if not all_files:
        print(f"警告：类别 {label} ({folder_path_pattern}) 未找到文件。")
        continue

    # 第一次划分：分离出测试集 (20%)
    train_val_files, test_files_current = train_test_split(
        all_files,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    # 第二次划分：从 train_val (80%) 中分离出验证集 (10% / 80% = 12.5%)
    val_size_relative = 0.125
    train_files_current, val_files_current = train_test_split(
        train_val_files,
        test_size=val_size_relative,
        random_state=42,
        shuffle=True
    )


    # --- 2. 复制文件到新文件夹 ---

    def copy_files(file_list, target_base_dir, current_label):
        """将文件列表中的文件复制到指定的目标子文件夹"""
        target_sub_dir = os.path.join(target_base_dir, str(current_label))
        count = 0
        for src_path in file_list:
            # 构建目标路径，保留原始文件名
            file_name = os.path.basename(src_path)
            dst_path = os.path.join(target_sub_dir, file_name)
            try:
                shutil.copy2(src_path, dst_path)  # copy2 保留文件元数据
                count += 1
            except Exception as e:
                print(f"复制文件失败: {src_path} -> {dst_path}. 错误: {e}")
        return count


    label_str = str(label)

    # 复制训练集文件
    train_count = copy_files(train_files_current, TRAIN_DIR, label_str)
    # 复制验证集文件
    val_count = copy_files(val_files_current, VAL_DIR, label_str)
    # 复制测试集文件
    test_count = copy_files(test_files_current, TEST_DIR, label_str)

    print(f"类别 {label_str}: Train: {train_count}, Val: {val_count}, Test: {test_count}")

print("\n--- 所有图片文件已按 70%/10%/20% 比例划分并复制完成！---")
print(f"新的数据集位于: {os.path.abspath(OUTPUT_ROOT)}")