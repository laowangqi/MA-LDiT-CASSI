import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim

# ==========================================
# 1. 传统御三家：PSNR & SSIM & SAM
# ==========================================

def calculate_psnr(img1, img2, data_range=1.0):
    """
    计算峰值信噪比 (PSNR)
    img1, img2 形状: [C, H, W]，值域 [0, 1]
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(data_range / torch.sqrt(mse))

def calculate_ssim(img1, img2, data_range=1.0):
    """
    计算结构相似度 (SSIM)
    使用 skimage 官方库，对 C 个通道分别计算取平均
    """
    # 转换为 numpy，形状变为 [H, W, C]
    im1_np = img1.permute(1, 2, 0).cpu().numpy()
    im2_np = img2.permute(1, 2, 0).cpu().numpy()
    
    # win_size 必须小于图像边长，且为奇数。切片通常是128，所以 win_size=7 是安全的
    val = ssim(im1_np, im2_np, data_range=data_range, channel_axis=-1, win_size=7)
    return val

def calculate_sam(img1, img2, eps=1e-8):
    """
    计算光谱角映射 (SAM - Spectral Angle Mapper)
    衡量两个光谱向量在多维空间中的夹角，单位为度 (Degrees)
    越小越好！
    """
    # 沿着通道维度求点积
    dot_product = torch.sum(img1 * img2, dim=0)
    # 求各自的 L2 范数
    norm1 = torch.norm(img1, dim=0)
    norm2 = torch.norm(img2, dim=0)
    
    # 计算余弦相似度并截断在 [-1, 1] 之间防止 arccos 报错
    cos_sim = dot_product / (norm1 * norm2 + eps)
    cos_sim = torch.clamp(cos_sim, -1.0 + eps, 1.0 - eps)
    
    # 算夹角（弧度转角度）
    angles = torch.acos(cos_sim) * (180.0 / torch.pi)
    return torch.mean(angles)

# ==========================================
# 2. HUD 论文专属顶级指标 (顶会逼格来源)
# ==========================================

def calculate_point_fidelity(Y_hat, Y_real, eps=1e-8):
    """
    Point Fidelity (F_p): 点保真度 (HUD 论文提出)
    衡量生成的每个像素，在真实图像中能找到的最相似像素的平均余弦相似度。
    越大越好 (最高为 1.0)。
    """
    C, H, W = Y_hat.shape
    
    # 把空间维度展平 -> [C, N] (N = H * W)
    y_hat_flat = Y_hat.reshape(C, -1)
    y_real_flat = Y_real.reshape(C, -1)
    
    # 沿着通道维度做 L2 归一化: y / ||y||
    y_hat_norm = y_hat_flat / (torch.norm(y_hat_flat, dim=0, keepdim=True) + eps)
    y_real_norm = y_real_flat / (torch.norm(y_real_flat, dim=0, keepdim=True) + eps)
    
    # 矩阵乘法计算 All-to-All 的余弦相似度矩阵 [N, N]
    # (如果图像是 128x128，这里就是 16384 x 16384 的矩阵，必须在 GPU 上算)
    sim_matrix = torch.matmul(y_hat_norm.t(), y_real_norm)
    
    # 对生成的每一个点（每一行），找到真实图像中最相似的点的相似度
    max_sims, _ = torch.max(sim_matrix, dim=1)
    
    # 求平均
    return torch.mean(max_sims)

def calculate_block_diversity(Y_hat, Y_real, block_size=16, eps=1e-8):
    """
    Block Diversity (D_b): 块多样性 (HUD 论文提出)
    衡量生成图像的区块分布是否过于死记硬背原图。
    """
    C, H, W = Y_hat.shape
    
    # 利用 unfold 把图像切分成 block_size x block_size 的块
    # [C, H, W] -> [C, block_size, block_size, Num_blocks]
    y_hat_blocks = F.unfold(Y_hat.unsqueeze(0), kernel_size=block_size, stride=block_size).squeeze(0)
    y_real_blocks = F.unfold(Y_real.unsqueeze(0), kernel_size=block_size, stride=block_size).squeeze(0)
    
    # 此时形状都是 [C * block_size * block_size, Num_blocks]
    # 我们把每个块看作一个巨大的向量，进行归一化
    y_hat_b_norm = y_hat_blocks / (torch.norm(y_hat_blocks, dim=0, keepdim=True) + eps)
    y_real_b_norm = y_real_blocks / (torch.norm(y_real_blocks, dim=0, keepdim=True) + eps)
    
    # 计算块与块之间的余弦相似度矩阵 [Num_blocks, Num_blocks]
    sim_matrix = torch.matmul(y_hat_b_norm.t(), y_real_b_norm)
    
    # 对每一个生成的块，找到真实图像中最匹配的块
    max_sims, _ = torch.max(sim_matrix, dim=1)
    
    return torch.mean(max_sims)


# ==========================================
# 3. 终极测试模块
# ==========================================
if __name__ == "__main__":
    print("🧪 正在测试高光谱评价指标体系...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 模拟两张 28 维，128x128 的高光谱图
    # Y_real = 真实图像，Y_hat = Diffusion 生成解压后的图像
    Y_real = torch.rand(28, 128, 128).to(device)
    
    # 故意在真实图像上加一点噪声作为生成的图，模拟优良但不完美的生成
    Y_hat = Y_real + 0.05 * torch.randn_like(Y_real)
    Y_hat = torch.clamp(Y_hat, 0.0, 1.0)
    
    # 算分！
    psnr_val = calculate_psnr(Y_hat, Y_real)
    ssim_val = calculate_ssim(Y_hat, Y_real)
    sam_val = calculate_sam(Y_hat, Y_real)
    
    # HUD 的专属高级指标
    fp_val = calculate_point_fidelity(Y_hat, Y_real)
    db_val = calculate_block_diversity(Y_hat, Y_real, block_size=16)
    
    print("\n📊 =============== 实验跑分报告 ===============")
    print(f"✅ PSNR (越大越好): {psnr_val.item():.2f} dB")
    print(f"✅ SSIM (越大越好, 最大1): {ssim_val:.4f}")
    print(f"✅ SAM  (越小越好): {sam_val.item():.4f} Degrees")
    print(f"🔥 HUD Point Fidelity (F_p) [点保真度]: {fp_val.item():.4f}")
    print(f"🔥 HUD Block Diversity (D_b) [块多样性]: {db_val.item():.4f}")
    print("=============================================\n")
    print("💡 评价脚本运转完美！等待 Diffusion 炼丹结束，直接把它的生成图喂进这个脚本即可！")