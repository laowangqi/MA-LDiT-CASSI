import torch
import torch.nn as nn

class HSILoss(nn.Module):
    def __init__(self, alpha=0.1):
        """
        联合损失函数： L = L1_Loss + alpha * SAM_Loss
        alpha: 用于平衡空间误差和光谱误差的权重
        """
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.alpha = alpha

    def forward(self, pred, target):
        """
        pred: 网络的输出 [Batch, 28, 128, 128]
        target: 真实图像 [Batch, 28, 128, 128]
        """
        # 1. 计算空间维度的基础误差 (保证图像不糊)
        loss_l1 = self.l1_loss(pred, target)
        
        # 2. 计算光谱角 SAM 误差 (保证光谱曲线不畸变)
        # 沿着波段维度 (dim=1) 计算点积
        dot_product = torch.sum(pred * target, dim=1)
        
        # 计算 pred 和 target 在 28 维空间里的向量模长
        norm_pred = torch.norm(pred, dim=1)
        norm_target = torch.norm(target, dim=1)
        
        # 计算余弦角度: cos(theta) = (A \cdot B) / (|A| * |B|)
        # 加上 1e-8 是为了防止除以 0 导致梯度爆炸 (NaN)
        cos_theta = dot_product / (norm_pred * norm_target + 1e-8)
        
        # 把 cos(theta) 限制在 [-1, 1] 范围内，防止 acos 报错
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-8, 1.0 - 1e-8)
        
        # 计算最终的夹角 (弧度值)，并对所有像素求平均
        sam_map = torch.acos(cos_theta)
        loss_sam = torch.mean(sam_map)
        
        # 3. 联合返回
        total_loss = loss_l1 + self.alpha * loss_sam
        
        return total_loss