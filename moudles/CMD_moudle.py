import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
import random

class PositionalEmbedding(nn.Module):
    def __init__(self, H_s: int, W_s: int, d_model: int):
        super(PositionalEmbedding, self).__init__()
        sequence_length = H_s * W_s #原始特征图H*W， 对应为L

        #初始化可学习的位置编码矩阵。1: Batch, L: 序列长度， C_D: 特征维度
        self.E_pos = nn.Parameter(torch.zeros(1, sequence_length, d_model))

    def forward(self, x):
        # x 形状: (B, L, C_D)
        return x + self.E_pos


class TransformerBlock(nn.Module):
    def __init__(self, d_heads: int = 8, d_model: int = 512, dropout: float = 0.1):
        super(TransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, d_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        # self.dropout1 = nn.Dropout(dropout)
        d_ff = d_model * 4
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),  # GELU是Transformer中常用的激活函数
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x, mask=None):
        norm_x = self.norm1(x)  # 对输入x进行归一化

        #通过多头自注意力计算输出
        attn_output, _ = self.mhsa(
            query=norm_x,
            key=norm_x,
            value=norm_x,
            attn_mask=mask  #
        )
        # 应用第一个 Dropout
        # attn_output = self.dropout1(attn_output)
        #残差连接
        Z_S_i = attn_output + x
        #归一化
        norm_y = self.norm2(Z_S_i)
        #MLP
        mlp_output = self.mlp(norm_y)
        #残差连接
        Z_S_o = mlp_output + Z_S_i
        return Z_S_o




class CMD(nn.Module):
    def __init__(self,
                 mask_ratio: float = 0.1,
                 d_layers: int = 4,
                 d_heads: int = 8,
                 d_model: int = 512,
                 dropout_rate: float = 0.1,
                 H_m: int = 224,
                 W_m: int = 224,
                 input_feat_dims: List[tuple] = [(56, 56), (28, 28), (14, 14)],
                 input_feat_channels: List[int] = [64, 128, 256]):
        super(CMD, self).__init__()
        self.mask_ratio = mask_ratio
        self.d_layers = d_layers
        self.d_model = d_model
        self.d_heads = d_heads
        self.H_s = int(H_m / 16)
        self.W_s = int(W_m / 16)
        self.conv_layers = nn.ModuleList()
        self.linear_layers = nn.ModuleList()
        self.re_layers = nn.ModuleList()
        self.pixel_shuffle_layers = nn.ModuleList()
        self.pos_embed = PositionalEmbedding(self.H_s, self.W_s, self.d_model)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_heads = self.d_heads, d_model=self.d_model, dropout=dropout_rate)  # 使用 d_model
            for _ in range(self.d_layers)
        ])

        for i, (H, W) in enumerate(input_feat_dims):
            # 检查尺寸是否可整除，以确定整数 k 和 s
            if H % self.H_s != 0 or W % self.W_s != 0:
                raise ValueError(f"输入尺寸 ({H}, {W}) 无法被目标尺寸 ({self.H_s}, {self.W_s}) 整除。")
            C = input_feat_channels[i]

            k = int(H / self.H_s)
            s = int(W / self.W_s)
            r = int(H / self.H_s)
            conv_layer = nn.Conv2d(
                in_channels=C,  # 通道数不变
                out_channels=C,
                kernel_size=k,
                stride=s,
                padding=0
            )
            self.conv_layers.append(conv_layer)
            linear_layer = nn.Linear(C, self.d_model)
            self.linear_layers.append(linear_layer)
            pixel_shuffle_layer = nn.PixelShuffle(r)
            self.pixel_shuffle_layers.append(pixel_shuffle_layer)
            C_ps = C * (r ** 2)
            re_layer = nn.Conv2d(
                in_channels=d_model,
                out_channels=C_ps,
                kernel_size=1,
                stride=1,
                padding=0
            )
            self.re_layers.append(re_layer)


    def _maskCreation(self, S_feat_s: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        B, C, H_s, W_s = S_feat_s.shape
        mask = torch.ones([B, 1, H_s, W_s])
        for b in range(B):
            f_r = random.uniform(0, mask_ratio)
            t_r = mask_ratio - f_r
            # 随机选取待掩码的频率点和时间点数量
            f_p = f_r * H_s
            t_p = t_r * W_s
            s_f_p = random.sample(list(range(H_s)), int(f_p))
            s_t_p = random.sample(list(range(W_s)), int(t_p))
            # 将对应频率和时间位置的值置0
            mask[b, :, s_f_p, :] = 0
            mask[b, :, :, s_t_p] = 0
        return mask

    def _decoder(self, masked_S_feat: torch.Tensor, i: int) -> torch.Tensor:
        B, C, H_s, W_s = masked_S_feat.shape
        #变换成(B, H_s, W_s, C)
        masked_S_feat_T = masked_S_feat.permute(0, 2, 3, 1)
        #展平成(B, H_s, W_s, C) -> (B, L, C)
        masked_S_flat = masked_S_feat_T.flatten(1, 2)
        #映射成为(B, L, C) -> (B, L, d_model)
        trans_S_flat = self.linear_layers[i](masked_S_flat)
        #添加位置编码
        trans_S_pe = self.pos_embed(trans_S_flat)

        #解码器叠加（B, L, d_model）
        transformer_output = trans_S_pe
        for block in self.transformer_blocks:
            transformer_output = block(transformer_output)
        return transformer_output


    def forward(self, S_feats: List[torch.Tensor], T_feats: List[torch.Tensor]) -> torch.Tensor:
        if len(S_feats) != len(T_feats) or len(S_feats) != 3:
            raise ValueError("学生和教师特征层列表的长度必须一致且为 3。")
            # 遍历 K_S = 3 个特征层
        L_CMD = 0.0

        for i, (S_feat, T_feat) in enumerate(zip(S_feats, T_feats)):
            # 增加形状匹配检查，确保 H, W 相同
            if S_feat.shape != T_feat.shape:
                raise ValueError(f"第 {i} 层的 S_feat 形状 {S_feat.shape} 与 T_feat 形状 {T_feat.shape} 不匹配。")
            B, C, H, W = S_feat.shape
            device = S_feat.device
            conv_s = self.conv_layers[i]
            # 1. 卷积降采样 S_feat -> S_feat_s (B, C, H_s, W_s)
            S_feat_s = conv_s(S_feat)

            # 2. 创建 Mask 并应用
            mask = self._maskCreation(S_feat_s, mask_ratio=self.mask_ratio).to(device)
            masked_S_feat = S_feat_s * mask

            # 3. Transformer 编码器 (B, C, H_s, W_s) -> (B, L, d_model)
            trans_S_feat_flat = self._decoder(masked_S_feat, i)

            # 4. 重塑到 2D 特征图 (B, L, d_model) -> (B, d_model, H_s, W_s)
            trans_S_feat_2d = trans_S_feat_flat.transpose(1, 2).reshape(B, self.d_model, self.H_s, self.W_s)

            # 5. 逆投影 (Re-projection) (B, d_model, H_s, W_s) -> (B, C_i*r^2, H_s, W_s)
            # re_layers[i]: d_model -> C_i * r^2
            re_S_feat_ps_in = self.re_layers[i](trans_S_feat_2d)

            # 6. PixelShuffle 上采样 (B, C_i*r^2, H_s, W_s) -> (B, C_i, H, W)
            re_S_feat = self.pixel_shuffle_layers[i](re_S_feat_ps_in)

            similarity = F.cosine_similarity(re_S_feat, T_feat, dim=1)
            distance = (1.0 - similarity).mean()

            L_CMD += distance
        return L_CMD










