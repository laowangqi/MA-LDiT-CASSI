import torch
import torch.nn as nn
import torch.nn.functional as F

class CASSIConditionEncoder(nn.Module):
    def __init__(self, in_bands=28, embed_dim=256, step=1):
        """
        巨兽级物理条件编码器
        负责吃进 y 和 mask，吐出指导 Diffusion 的高级 Prompt
        """
        super().__init__()
        self.in_bands = in_bands
        self.step = step
        
        # 输入维度: 28(移位后的y) + 1(Mask) = 29
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_bands + 1, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, padding=1),
            nn.GELU()
        )

    def shift_back(self, y):
        """ 核心物理逆操作：把 155 宽度的 y，逆向切片拼成 28x128x128 的伪 3D 图 """
        B, _, H, W_disp = y.shape
        W = W_disp - self.step * (self.in_bands - 1)
        
        y_shifted = torch.zeros((B, self.in_bands, H, W), device=y.device)
        for i in range(self.in_bands):
            # 怎么平移过去的，就怎么截取回来
            y_shifted[:, i, :, :] = y[:, 0, :, i * self.step : i * self.step + W]
        return y_shifted

    def forward(self, y, mask):
        # 1. 物理移位对齐 (y 变成伪 3D) -> [B, 28, 128, 128]
        y_align = self.shift_back(y)
        
        # 2. 空间级联：把物理观测和 Mask 硬件信息死死绑定 -> [B, 29, 128, 128]
        # 这一步告诉网络：哪个像素是被遮挡的，哪个是真实透光的！
        condition_input = torch.cat([y_align, mask], dim=1)
        
        # 3. 提取高级条件特征 -> [B, embed_dim, 128, 128]
        cond_feature = self.feature_extractor(condition_input)
        return cond_feature

class MaskAwareCrossAttentionBlock(nn.Module):
    def __init__(self, latent_dim=8, cond_dim=256, num_heads=4):
        """
        潜空间掩膜交叉注意力层 (MA-LDiT 的心脏)
        """
        super().__init__()
        self.num_heads = num_heads
        
        # 将潜变量 z (Query) 映射到注意力空间
        self.q_proj = nn.Conv2d(latent_dim, cond_dim, kernel_size=1)
        
        # 将条件特征 (Key, Value) 映射到注意力空间
        self.k_proj = nn.Conv2d(cond_dim, cond_dim, kernel_size=1)
        self.v_proj = nn.Conv2d(cond_dim, cond_dim, kernel_size=1)
        
        # 输出融合后的特征，维度还原回 latent_dim
        self.out_proj = nn.Conv2d(cond_dim, latent_dim, kernel_size=1)
        self.norm1 = nn.GroupNorm(8, latent_dim)
        self.norm2 = nn.GroupNorm(8, cond_dim)

    def forward(self, z, cond_feature):
        """
        z: 潜空间的高斯噪声或中间状态 [B, 8, 128, 128]
        cond_feature: Condition Encoder 吐出的物理提示 [B, 256, 128, 128]
        """
        B, C_z, H, W = z.shape
        _, C_cond, _, _ = cond_feature.shape
        
        # 1. 准备 Query (来自正在被去噪的潜空间图像)
        q = self.q_proj(self.norm1(z)).view(B, C_cond, -1).permute(0, 2, 1) # [B, H*W, C_cond]
        
        # 2. 准备 Key 和 Value (来自不可撼动的物理光学观测)
        k = self.k_proj(self.norm2(cond_feature)).view(B, C_cond, -1)       # [B, C_cond, H*W]
        v = self.v_proj(cond_feature).view(B, C_cond, -1).permute(0, 2, 1)  # [B, H*W, C_cond]
        
        # 3. 计算缩放点积注意力 (Scaled Dot-Product Attention)
        # 数学意义：潜空间的每个点，都在全图寻找最匹配的物理测量依据！
        attn_scores = torch.bmm(q, k) * (C_cond ** -0.5)
        attn_probs = F.softmax(attn_scores, dim=-1)
        
        # 4. 融合物理特征
        attn_out = torch.bmm(attn_probs, v) # [B, H*W, C_cond]
        attn_out = attn_out.permute(0, 2, 1).view(B, C_cond, H, W)
        
        # 5. 残差连接：将学到的物理边界注入回潜变量
        out = z + self.out_proj(attn_out)
        return out