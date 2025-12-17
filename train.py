from models.student_model import StudentCNN
from models.teacher_model import TeacherResNet18
from moudles.DBD_moudle import DBD
from moudles.CMD_moudle import CMD
import torch.optim as optim
import torch.nn as nn
from function import *
from torch.optim.lr_scheduler import CosineAnnealingLR
from datetime import datetime

def main():
    num_epochs = 20        #训练epoch
    lr = 0.001             #学习率
    best_val_acc = 0.0
    alpha = 0.1            #DBD权重
    beta = 0.1             #CMD权重
    num_classes = 5        #分类类别
    batch_size = 16
    num_workers = 4
    #加载教师模型预训练权重
    teacher_weight_path = './teacher_result/best_teacher_model_2025_12_15_16_58.pth'
    # --- 路径和数据加载 ---
    base_path = "D:/DataSets/ShipEar_Mel/datasets"
    class_folders = {
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
    }
    #-----DBD超参数---------------
    dbd_r_params = [4, 2, 1]       #圆形滤波器半径，依次减少,  56*56半径为4， 28*28半径为2， 14*14半径为1
    #----------------------------

    #-----CMD超参数---------------
    d_heads = 8            #多头注意力机制
    d_layers = 4           #decoder堆叠层数
    d_model = 256          #decoder维度
    mask_ratio = 0.1       #掩码比例
    #-----------------------------------

    now = datetime.now()
    timestamp = now.strftime("%Y_%m_%d_%H_%M")
    model_save_path = f'./student_result/dbd_student_model_{timestamp}.pth'
    print(f"Model will be saved to: {model_save_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #创建教师和学生模型
    teacher_model = TeacherResNet18(num_classes=num_classes).to(device)
    student_model = StudentCNN(num_classes=num_classes).to(device)

    #加载模块DBD, CMD
    dbd_criterion = DBD(r_values=dbd_r_params).to(device)
    # cmd_criterion = CMD(d_heads=d_heads, d_model=d_model, d_layers=d_layers, mask_ratio=mask_ratio).to(device)

    #加载教师预训练权重，冻结权重
    load_teacher_weights(teacher_model, teacher_weight_path)
    print("\n--- 冻结验证 ---")
    first_param_name = next(iter(teacher_model.named_parameters()))[0]
    first_param = next(iter(teacher_model.parameters()))
    print(f"教师模型第一个参数 '{first_param_name}' 的 requires_grad: {first_param.requires_grad}")

    #加载训练集，验证集， 测试集
    train_dataset = load_data_from_folders("train", base_path, class_folders)
    val_dataset = load_data_from_folders("val", base_path, class_folders)
    test_dataset = load_data_from_folders("test", base_path, class_folders)

    print(f"Train size: {len(train_dataset)}")
    print(f"Validation size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    #交叉熵损失作为目标损失，AdamW优化器， 余弦退火优化学习率
    criterion = nn.CrossEntropyLoss()  # 损失函数定义
    optimizer = optim.AdamW(student_model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        student_model.train()
        teacher_model.eval()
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
            with torch.no_grad():
                T_logits, T_feats = teacher_model(inputs)
            S_logits, S_feats = student_model(inputs)

            #输入学生特征图和教师特征图，构建损失
            dbd_loss = dbd_criterion(S_feats, T_feats) * alpha
            # cmd_loss = cmd_criterion(S_feats, T_feats) * beta

            ce_loss = criterion(S_logits, labels)
            loss = ce_loss + dbd_loss
            # loss = ce_loss

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

            # **** 实时更新进度条上的损失值 ****
            # train_loop.set_postfix(
            #     loss=f"{loss.item():.4f}",
            #     ce=f"{ce_loss.item():.4f}",
            #     dbd=f"{dbd_loss.item():.4f}",
            #     cmd=f"{cmd_loss.item():.4f}"
            # )
            train_loop.set_postfix(
                loss=f"{loss.item():.4f}",
                ce=f"{ce_loss.item():.4f}"
            )
            # **********************************************
        train_loss = running_loss / len(train_dataset)

        # --- 验证阶段 ---
        val_loss, val_acc, val_f1, val_auc = evaluate_model(
            student_model, val_loader, device, num_classes, criterion  # 传入 criterion
        )
        # *** 更新学习率 ***
        scheduler.step()

        print(f"Epoch [{epoch + 1}/{num_epochs}], "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val ACC: {val_acc:.4f}, "
              f"Val F1: {val_f1:.4f}, "
              f"Val AUC: {val_auc:.4f}")

        # 保存最佳模型 (根据 ACC )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(student_model.state_dict(), model_save_path)
            print(f">>> Saved best model (ACC Score improved) to {model_save_path} <<<")


    # --- 最终测试阶段 ---
    print("\n--- 训练完成，开始最终测试 ---")
    # 加载最佳模型
    try:
        student_model.load_state_dict(torch.load(model_save_path))
    except FileNotFoundError:
        print("Warning: best_student_model.pth not found. Using the model from the last epoch for testing.")

    test_loss, test_acc, test_f1, test_auc = evaluate_model(
        student_model, test_loader, device, num_classes, criterion  # 传入 criterion
    )
    print("\n--- 最终评估结果 ---")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test ACC: {test_acc:.4f}")
    print(f"Test F1 Score: {test_f1:.4f}")
    print(f"Test AUC: {test_auc:.4f}")

if __name__ == "__main__":
    main()

#student 10epoch
#student 30epoch










