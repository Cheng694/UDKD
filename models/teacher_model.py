import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

class TeacherResNet18(nn.Module):
    def __init__(self, num_classes=5):
        super(TeacherResNet18, self).__init__()

        # 1. 仅创建 ResNet-18 的结构，不加载官方预训练权重
        self.resnet = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        # 2. 拆分模型结构，方便在指定位置提取特征
        self.conv1 = self.resnet.conv1
        self.bn1 = self.resnet.bn1
        self.relu = self.resnet.relu
        self.maxpool = self.resnet.maxpool

        self.layer1 = self.resnet.layer1
        self.layer2 = self.resnet.layer2
        self.layer3 = self.resnet.layer3
        self.layer4 = self.resnet.layer4  # layer4 之后是最终特征

        # 3. 替换最终分类层
        self.avgpool = self.resnet.avgpool
        self.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        T_feat1 = self.layer1(x)
        T_feat2 = self.layer2(T_feat1)
        T_feat3 = self.layer3(T_feat2)
        T_feat4 = self.layer4(T_feat3)
        x = self.avgpool(T_feat4)
        T_logits = self.fc(torch.flatten(x, 1))

        # T_feat_2 形状: (B, 128, H/16, W/16)
        return T_logits, [T_feat1, T_feat2, T_feat3]
