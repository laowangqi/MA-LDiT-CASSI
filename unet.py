import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. 正弦时间步编码 (Time Embedding)
# ==========================================
# 作用：让网络知道当前是在去噪的第几步 (t)。
# 刚开始全是噪声时 (t 很大)，网络要看大轮廓；快结束时 (t 很小)，网络要修补细节。
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# ==========================================
# 2. 基础残差块 (带时间注入)
# ==========================================
# 作用：用 3x3 卷积提取空间几何特征，同时把时间步 t 的信息注入到通道中
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        # 时间投影层：把时间向量映射到和输出通道一样的维度
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        # 两次 3x3 卷积提取空间特征 (找气球的边缘、材质的纹理)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.transform = nn.Sequential(
            nn.GroupNorm(8, out_channels), # 使用 GroupNorm 对小 BatchSize 更友好
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels)
        )
        
        # 跨通道残差连接
        self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(x)
        # 核心：把时间信息加到特征图上！
        time_emb = self.time_mlp(t)[:, :, None, None]
        h = h + time_emb
        h = self.transform(h)
        return h + self.residual_conv(x)

# ==========================================
# 3. 极简空间自注意力 (Self-Attention)
# ==========================================
# 作用：让相隔很远的像素也能互相交流 (比如左下角的红色气球和右上角的红色气球)
class Attention(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.to_qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.to_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        # 展平空间维度 [B, C, H, W] -> [B, Heads, C/Heads, H*W]
        q, k, v = map(lambda t: t.view(b, self.heads, c // self.heads, h * w), qkv)
        
        # 计算注意力分数矩阵
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        attn = dots.softmax(dim=-1)
        
        # 融合特征
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = out.reshape(b, c, h, w)
        return self.to_out(out) + x

# ==========================================
# 4. 主网络：轻量化边缘去噪 U-Net
# ==========================================
class EdgeLightUNet(nn.Module):
    def __init__(self, in_channels=8, out_channels=8, time_emb_dim=128):
        super().__init__()
        
        # 时间编码器
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU()
        )
        
        # --- 降采样路径 (Encoder) ---
        # 极简通道设计：64 -> 128 -> 256 (彻底压缩参数量)
        self.conv0 = nn.Conv2d(in_channels, 64, 3, padding=1)
        self.down1 = Block(64, 128, time_emb_dim)
        self.pool1 = nn.MaxPool2d(2)
        
        self.down2 = Block(128, 256, time_emb_dim)
        self.pool2 = nn.MaxPool2d(2)
        
        # --- 瓶颈层 (Bottleneck) ---
        # 只有在特征图最小的地方，才使用极其吃算力的 Attention 机制
        self.bot1 = Block(256, 256, time_emb_dim)
        self.attn = Attention(256)
        self.bot2 = Block(256, 256, time_emb_dim)
        
        # --- 升采样路径 (Decoder) ---
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    # 修正：瓶颈升采样 u1(256) + 编码器跳跃连接 x2(256) = 512
        self.up_block1 = Block(512, 128, time_emb_dim)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # 修正：升采样 u2(128) + 编码器跳跃连接 x1(128) = 256
        self.up_block2 = Block(256, 64, time_emb_dim)
        
        # 最终输出预测的噪声 (形状与输入完全一致：8 维)
        self.out_conv = nn.Conv2d(64, out_channels, 1)

    def forward(self, x, time):
        # 1. 获取当前时间步的编码
        t = self.time_mlp(time)
        
        # 2. 降采样特征提取
        x0 = self.conv0(x)
        x1 = self.down1(x0, t)
        p1 = self.pool1(x1)
        
        x2 = self.down2(p1, t)
        p2 = self.pool2(x2)
        
        # 3. 瓶颈层注意力交互
        b = self.bot1(p2, t)
        b = self.attn(b)
        b = self.bot2(b, t)
        
        # 4. 升采样并拼接 (Skip Connections)
        u1 = self.up1(b)
        u1 = torch.cat([u1, x2], dim=1) # 拼接高分辨率的空间特征
        u1 = self.up_block1(u1, t)
        
        u2 = self.up2(u1)
        u2 = torch.cat([u2, x1], dim=1)
        u2 = self.up_block2(u2, t)
        
        # 5. 输出预测的噪声
        return self.out_conv(u2)

# ================== 代码测试 ==================
if __name__ == "__main__":
    # 模拟一张 8维的 Latent Map，大小为 128x128
    dummy_x = torch.randn(2, 8, 128, 128)
    # 模拟随机时间步 (比如第 50 步和第 800 步)
    dummy_t = torch.tensor([50, 800])
    
    # 实例化网络
    model = EdgeLightUNet(in_channels=8, out_channels=8)
    
    # 前向传播
    pred_noise = model(dummy_x, dummy_t)
    
    print(f"输入形状: {dummy_x.shape}")
    print(f"输出形状: {pred_noise.shape}")
    print(f"网络参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

