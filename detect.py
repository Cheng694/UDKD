import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import os
from models.student_model import StudentCNN
CLASS_MAP = {
    0: "A",
    1: "B",
    2: "C",
    3: "D",
    4: "E"
}
def load_student_model(model_path, num_classes=5, device='0'):
    model = StudentCNN(num_classes=num_classes)
    # 加载权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval() # 切换到评估模式
    return model

def get_inference_transform():
    # 必须与训练时使用的预处理一致
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])


def predict_single_image(model, image_path, class_map, device='cpu'):
    """
    对单个图片执行推理，并返回图片名和预测结果。
    """

    # 1. 获取图片名称
    image_filename = os.path.basename(image_path)

    # 2. 加载和预处理图片
    try:
        image = Image.open(image_path).convert('RGB')
        transform = get_inference_transform()
        input_tensor = transform(image)
        # PyTorch 模型需要 BxCxHxW 格式的输入，因此增加一个批次维度 (batch size=1)
        input_batch = input_tensor.unsqueeze(0).to(device)
    except Exception as e:
        return image_filename, f"错误: 无法加载或处理图片 - {e}"

    # 3. 模型推理
    with torch.no_grad():  # 推理时不需要计算梯度
        S_logits, _ = model(input_batch)
        outputs = S_logits

    # 4. 结果处理
    # 使用 softmax 得到概率分布
    probabilities = F.softmax(outputs, dim=1)
    # 找到最高概率的类别索引
    _, predicted_class_index = torch.max(outputs, 1)

    # 5. 格式化结果
    predicted_index = predicted_class_index.item()
    predicted_class_name = class_map.get(predicted_index, "未知类别")
    confidence = probabilities[0, predicted_index].item()

    return image_filename, f"预测结果: {predicted_class_name} (置信度: {confidence:.4f})"

if __name__ == "__main__":

    # 1. 配置参数
    MODEL_WEIGHTS_PATH = './student_result/none_student_model_2025_12_15_15_43.pth'  # 确保路径正确
    # 假设要预测的图片路径
    TEST_IMAGE_PATH = 'E_309.jpg'

    # 2. 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 3. 加载模型
    try:
        student_model = load_student_model(
            model_path=MODEL_WEIGHTS_PATH,
            num_classes=5,
            device=device
        )
        print("模型加载成功。")
    except FileNotFoundError:
        print(f"错误: 找不到模型权重文件 '{MODEL_WEIGHTS_PATH}'。请先运行训练脚本并确保路径正确。")
        exit()
    except Exception as e:
        print(f"加载模型时发生错误: {e}")
        exit()

    # 4. 执行推理
    image_name, result = predict_single_image(
        student_model,
        TEST_IMAGE_PATH,
        CLASS_MAP,
        device
    )

    # 5. 打印结果
    print("\n--- 推理结果 ---")
    print(f"图片名称: {image_name}")
    print(f"模型输出: {result}")