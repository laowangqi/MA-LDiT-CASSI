import torch
import torch.nn as nn

class SpectralAutoencoder(nn.Module):
    def __init__(self, in_bands=28, latent_dim=8):
        super().__init__()
        
        # ==========================================
        # 编码器 (Encoder): 纯粹的光谱维压缩 (Pixel-wise)
        # ==========================================
        self.encoder = nn.Sequential(
            # ★ 核心修改：使用 1x1 卷积！
            # 这样网络只能在 28 个通道之间找关系，绝对不会受周围像素干扰
            nn.Conv2d(in_bands, 128, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 为了保留一点点空间平滑性，我们在中间加一层轻量级的 3x3
            # 这叫 "瓶颈结构 (Bottleneck)"
            nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=4), 
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 32, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 最终映射到 Latent 空间 (32 -> 8)
            nn.Conv2d(32, latent_dim, kernel_size=1)
        )

        # ==========================================
        # 解码器 (Decoder): 从隐空间重建高光谱
        # ==========================================
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_dim, 32, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(32, 128, kernel_size=3, padding=1, groups=4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 128, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 最后一层：重建 28 个波段
            nn.Conv2d(128, in_bands, kernel_size=1),
            nn.Sigmoid() 
        )

    def forward(self, x):
        latent_map = self.encoder(x)
        reconstructed_x = self.decoder(latent_map)
        return reconstructed_x, latent_map

# --- 算力验证 ---
if __name__ == "__main__":
    # 模拟你的 DataLoader 吐出的数据: Batch=8, 波段=28, 尺寸=128x128
    dummy_input = torch.randn(8, 28, 128, 128)
    
    # 实例化网络并移至 GPU (如果你在 4090 上跑)
    model = SpectralAutoencoder(in_bands=28, latent_dim=4)
    
    # 前向传播
    output, latent = model(dummy_input)
    
    print(f"喂入网络的 3D 原图维度: {dummy_input.shape}")
    print(f"被压缩后的 Latent 本征维度 (准备送给 Diffusion 的数据): {latent.shape}")
    print(f"Autoencoder 尝试还原的输出维度: {output.shape}")
    
    # 统计一下参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"网络总参数量: {total_params / 1e6:.4f} M (百万)")