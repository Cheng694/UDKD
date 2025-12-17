import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class DBD(nn.Module):
    def __init__(self, r_values: List[int]):
        super(DBD, self).__init__()
        self.r_values = r_values
    def _create_frequency_masks(self, H: int, W: int, r: int, device: torch.device) -> torch.Tensor:
        # rfft2 的输出宽度为 W // 2 + 1
        W_prime = W // 2 + 1
        # 对于未进行 fftshift 的频谱，H 维度上的低频部分在 0 和 H-1 附近 (周期性)
        h = torch.arange(H, device=device)
        # 计算每个频率点到低频中心 (0) 的距离 (考虑到频谱的周期性)
        h_dist = torch.min(h, H - h)
        w_prime = torch.arange(W_prime, device=device)
        w_dist = w_prime
        # 欧氏距离 D = sqrt(h_dist^2 + w_dist^2)
        D = torch.sqrt(
            h_dist.float().unsqueeze(1) ** 2 +
            w_dist.float().unsqueeze(0) ** 2
        )
        # 低通滤波器选择距离中心 (低频) 小于等于 r 的部分 (圆形) [cite: 1478, 1479]
        Phi = (D <= r).float()
        # 最终形状: (1, 1, H, W')
        return Phi.unsqueeze(0).unsqueeze(0)

    def _cosine_distance(self, S: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        S_flat = S.flatten(start_dim=1)
        T_flat = T.flatten(start_dim=1)
        similarity = F.cosine_similarity(S_flat, T_flat, dim=1, eps=1e-8)
        distance = 1.0 - similarity
        return distance.mean()

    def forward(self, S_feats: List[torch.Tensor], T_feats: List[torch.Tensor]) -> torch.Tensor:

        if len(S_feats) != len(T_feats) or len(S_feats) != 3:
            raise ValueError("学生和教师特征层列表的长度必须一致且为 3。")
            # 遍历 K_S = 3 个特征层
        L_DBD = 0.0

        for i, (S_feat, T_feat) in enumerate(zip(S_feats, T_feats)):
            # 增加形状匹配检查，确保 H, W 相同
            if S_feat.shape != T_feat.shape:
                raise ValueError(f"第 {i} 层的 S_feat 形状 {S_feat.shape} 与 T_feat 形状 {T_feat.shape} 不匹配。")
            B, C, H, W = S_feat.shape
            device = S_feat.device
            S_feat_fft = torch.fft.rfft2(S_feat, dim=(-2, -1))
            T_feat_fft = torch.fft.rfft2(T_feat, dim=(-2, -1))

            current_r = self.r_values[i]
            if current_r < 1:
                current_r = 1
            Phi = self._create_frequency_masks(H, W, current_r, device)
            S_feat_fft_low = S_feat_fft * Phi
            S_feat_fft_high = S_feat_fft * (1.0 - Phi)
            T_feat_fft_low = T_feat_fft * Phi
            T_feat_fft_high = T_feat_fft * (1.0 - Phi)

            F_S_low = torch.fft.irfft2(S_feat_fft_low, s=(H, W), dim=(-2, -1))
            F_S_high = torch.fft.irfft2(S_feat_fft_high, s=(H, W), dim=(-2, -1))
            F_T_low = torch.fft.irfft2(T_feat_fft_low, s=(H, W), dim=(-2, -1))
            F_T_high = torch.fft.irfft2(T_feat_fft_high, s=(H, W), dim=(-2, -1))


            p_l_i = self._cosine_distance(F_S_low, F_T_low)
            p_h_i = self._cosine_distance(F_S_high, F_T_high)

            L_DBD += (p_l_i + p_h_i) / 2.0
        return L_DBD






