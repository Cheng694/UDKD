import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


file_path = "D:/DataSets/ShipEar_Mel/"


class MelDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        # 核心修正 1：如果用户没有传入 transform，我们至少要确保它能被转换为 Tensor。
        # 否则 DataLoader 会报错。
        self.transform = transform if transform else transforms.ToTensor()

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # 打开3通道图像
        image = Image.open(self.file_paths[idx]).convert('RGB')  # 'L' 表示灰度

        # 确保标签是 torch.Tensor 且为 Long类型，
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        # 使用 self.transform 转换图像
        image = self.transform(image)

        return image, label
