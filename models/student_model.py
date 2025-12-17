import torch
import torch.nn as nn
class StudentCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(StudentCNN, self).__init__()
        # Stage 1: Conv-BN-ReLU
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=4, padding=3, bias=False),  # 1/4 尺寸
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.align_conv_1 = nn.Conv2d(16, 64, kernel_size=1, stride=1, padding=0)

        # Stage 2: Conv-BN-ReLU (原始输出通道数 64)
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 1/16 尺寸
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # 将 Stage 2 原始输出的 64 通道 提升到 教师模型 layer2 的 128 通道
        self.align_conv_2 = nn.Conv2d(32, 128, kernel_size=1, stride=1, padding=0)

        # Stage 3: Conv-BN-ReLU (输入是 Stage 2 原始输出 64 通道)
        self.conv_block_3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 1/32 尺寸
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.align_conv_3 = nn.Conv2d(64, 256, kernel_size=1, stride=1, padding=0)

        # 最终分类层
        self.global_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        S_feat1_raw = self.conv_block_1(x)
        S_feat1 = self.align_conv_1(S_feat1_raw)

        # S_feat_2_raw: 原始 Stage 2 的输出 (64 通道)
        S_feat2_raw = self.conv_block_2(S_feat1_raw)
        S_feat2 = self.align_conv_2(S_feat2_raw)


        # S_feat_3: Stage 3 的最终特征 (128 通道)
        S_feat3_raw = self.conv_block_3(S_feat2_raw)
        S_feat3 = self.align_conv_3(S_feat3_raw)

        # 最终分类
        x = self.global_avgpool(S_feat3_raw)
        S_logits = self.fc(torch.flatten(x, 1))

        # 返回 Logits 和 layer2 的对齐特征
        return S_logits, [S_feat1, S_feat2, S_feat3]