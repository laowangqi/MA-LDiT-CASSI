import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# (1. Condition Encoder 和 3. TimeEmbedding 保持不变，直接复用你之前的代码)
class CASSIConditionEncoder(nn.Module):
    def __init__(self, in_bands=28, embed_dim=256, step=2):
        super().__init__()
        self.in_bands = in_bands
        self.step = step
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_bands + 1, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, padding=1),
            nn.GELU()
        )
    def shift_back(self, y):
        B, _, H, W_disp = y.shape
        W = W_disp - self.step * (self.in_bands - 1)
        y_shifted = torch.zeros((B, self.in_bands, H, W), device=y.device)
        for i in range(self.in_bands):
            y_shifted[:, i, :, :] = y[:, 0, :, i * self.step : i * self.step + W]
        return y_shifted
    def forward(self, y, mask):
        y_align = self.shift_back(y)
        condition_input = torch.cat([y_align, mask], dim=1)
        return self.feature_extractor(condition_input)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return self.mlp(embeddings)

# ==========================================
# 🆕 究极进化：完整的 Mask-Aware DiT Block
# ==========================================
class FullDiTBlock(nn.Module):
    def __init__(self, hidden_dim=256, cond_dim=256, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        # 每个头的维度，比如 256 / 8 = 32
        self.head_dim = hidden_dim // num_heads 
        
        # 1. 空间自注意力
        self.norm1 = nn.GroupNorm(32, hidden_dim)
        self.qkv_proj = nn.Conv2d(hidden_dim, hidden_dim * 3, kernel_size=1)
        self.self_attn_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        
        # 2. 掩膜交叉注意力
        self.norm2 = nn.GroupNorm(32, hidden_dim)
        self.norm_cond = nn.GroupNorm(32, cond_dim)
        self.q_proj_cross = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        self.k_proj_cross = nn.Conv2d(cond_dim, hidden_dim, kernel_size=1)
        self.v_proj_cross = nn.Conv2d(cond_dim, hidden_dim, kernel_size=1)
        self.cross_attn_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        
        # 3. 前馈神经网络 FFN
        self.norm3 = nn.GroupNorm(32, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim * 4, hidden_dim, kernel_size=1)
        )

    def forward(self, x, cond_feat):
        B, C, H, W = x.shape
        N = H * W
        
        # ========================================================
        # 🚀 模块一：Self-Attention (启用 SDPA 显存魔术)
        # ========================================================
        norm_x = self.norm1(x)
        # 映射并拆分成多头格式: [B, 3, heads, head_dim, N]
        qkv = self.qkv_proj(norm_x).view(B, 3, self.num_heads, self.head_dim, N)
        # 调整为 SDPA 标准要求格式: [B, heads, N, head_dim]
        qkv = qkv.permute(1, 0, 2, 4, 3) 
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # ⚡⚡⚡ 核心黑魔法：PyTorch 底层自动调用 Flash Attention
        # 它根本不会在你的显存里生成那个 17GB 的矩阵！
        attn_out = F.scaled_dot_product_attention(q, k, v)
        
        # 还原回图像特征格式
        attn_out = attn_out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        x = x + self.self_attn_out(attn_out)
        
        # ========================================================
        # 🚀 模块二：Cross-Attention (向物理掩膜请教)
        # ========================================================
        norm_x2 = self.norm2(x)
        norm_c = self.norm_cond(cond_feat)
        
        q_c = self.q_proj_cross(norm_x2).view(B, self.num_heads, self.head_dim, N).permute(0, 1, 3, 2)
        k_c = self.k_proj_cross(norm_c).view(B, self.num_heads, self.head_dim, N).permute(0, 1, 3, 2)
        v_c = self.v_proj_cross(norm_c).view(B, self.num_heads, self.head_dim, N).permute(0, 1, 3, 2)
        
        # ⚡⚡⚡ 再次使用 SDPA 榨干硬件性能
        cross_out = F.scaled_dot_product_attention(q_c, k_c, v_c)
        
        cross_out = cross_out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        x = x + self.cross_attn_out(cross_out)
        
        # ========================================================
        # 🚀 模块三：FFN (残差连接)
        # ========================================================
        x = x + self.ffn(self.norm3(x))
        
        return x
# ==========================================
# 4. 重装版 MA-LDiT 骨架
# ==========================================
class MA_LDiT(nn.Module):
    def __init__(self, latent_dim=8, hidden_dim=256, cond_dim=256, time_dim=512, num_blocks=6):
        super().__init__()
        self.time_mlp = TimeEmbedding(time_dim)
        self.condition_encoder = CASSIConditionEncoder(embed_dim=cond_dim, step=2)
        
        # 🌟 核心救命机制：Patchify (空间降采样)
        # 将 256x256 压缩到 128x128，序列长度暴降 16 倍！
        self.patch_embed = nn.Conv2d(latent_dim, hidden_dim, kernel_size=4, stride=4)
        
        # 物理条件特征也需要同步缩放以对齐空间维度
        self.cond_downsample = nn.Conv2d(cond_dim, cond_dim, kernel_size=4, stride=4)
        
        # 堆叠巨量 Transformer Blocks
        self.blocks = nn.ModuleList([
            FullDiTBlock(hidden_dim=hidden_dim, cond_dim=cond_dim) for _ in range(num_blocks)
        ])
        
        self.time_projs = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Linear(time_dim, hidden_dim)) for _ in range(num_blocks)
        ])
        
        # 🌟 核心救命机制：Unpatchify (空间反卷积还原)
        self.final_norm = nn.GroupNorm(32, hidden_dim)
        self.unpatch_embed = nn.ConvTranspose2d(hidden_dim, latent_dim, kernel_size=4, stride=4)

    def forward(self, z_t, t, y, mask):
        # 1. 提取时间与条件特征
        t_emb = self.time_mlp(t)
        cond_feat = self.condition_encoder(y, mask) # [B, cond_dim, 256, 256]
        
        # 2. 空间降维 (Patchify) -> 维度变为 128x128
        h = self.patch_embed(z_t) 
        cond_feat = self.cond_downsample(cond_feat) 
        
        # 3. 在极其清爽的 128x128 序列上跑重型 Transformer
        for block, time_proj in zip(self.blocks, self.time_projs):
            shift = time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
            h = h + shift
            h = block(h, cond_feat)
            
        # 4. 空间还原 (Unpatchify) -> 完美回到 256x256
        h = self.final_norm(h)
        h = F.silu(h)
        out = self.unpatch_embed(h)
        
        return out

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🚀 正在初始化 [重装版] MA-LDiT 巨兽架构...")
    # 这里我们启用 256 维隐层，堆叠 6 层 Block
    model = MA_LDiT(hidden_dim=256, num_blocks=6).to(device)
    
    Batch = 2  # 测试时减小点 Batch，防爆显存
    z_t = torch.randn(Batch, 8, 128, 128).to(device)
    t = torch.randint(0, 1000, (Batch,)).to(device)
    y = torch.randn(Batch, 1, 128, 182).to(device)
    mask = torch.randint(0, 2, (Batch, 1, 128, 128), dtype=torch.float32).to(device)
    
    print("\n⚔️ 正在执行前向传播 (Forward Pass)...")
    noise_pred = model(z_t, t, y, mask)
    
    print(f"🎯 模型预测输出维度: {noise_pred.shape}")
    print(f"📊 模型总参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} M")