import os
import torch
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from tqdm import tqdm

# 导入你的两大核心引擎
from model import SpectralAutoencoder
from unet import EdgeLightUNet

# 导入工业级调度器
from diffusers import DDPMScheduler

# 导入刚刚写好的 5 把“量天尺”
from evaluate import calculate_psnr, calculate_ssim, calculate_sam, calculate_point_fidelity, calculate_block_diversity

def get_real_patch(mat_path, patch_size=128):
    """
    辅助函数：从真实数据中切一个 128x128 的块，用来做评价指标的 Ground Truth 对比
    """
    mat_dict = sio.loadmat(mat_path)
    data_key = [k for k in mat_dict.keys() if not k.startswith('__')][0]
    hsi_data = mat_dict[data_key].astype(np.float32)
    hsi_data = hsi_data / (np.max(hsi_data) + 1e-8)
    
    # 取中心裁剪
    H, W, C = hsi_data.shape
    r = (H - patch_size) // 2
    c = (W - patch_size) // 2
    patch = hsi_data[r:r+patch_size, c:c+patch_size, :]
    
    # 转换为 Tensor [C, H, W]
    return torch.from_numpy(patch).permute(2, 0, 1)

def extract_rgb(hsi_tensor, r_band=27, g_band=17, b_band=7):
    """
    将 28 维高光谱提取为 3 维 RGB 伪彩图用于可视化
    """
    rgb = hsi_tensor[[r_band, g_band, b_band], :, :].cpu().numpy()
    rgb = np.transpose(rgb, (1, 2, 0))
    # 简单的拉伸以增强显示效果
    rgb = np.clip(rgb / (np.max(rgb) + 1e-8), 0, 1)
    return rgb

def main():
    # ==========================================
    # 1. 终极参数配置
    # ==========================================
    # 替换为你实际跑出来的最好权重路径！
    AUTOENCODER_WEIGHT = './checkpoints/spectral_autoencoder_ep1200.pth' 
    DIFFUSION_WEIGHT = './checkpoints_diffusion/diffusion_unet_ep900.pth'
    
    # 找一张真实图作为评价基准
    REAL_DATA_PATH = './CAVE_512_28/scene25.mat' 
    
    LATENT_DIM = 8
    PATCH_SIZE = 256
    NUM_INFERENCE_STEPS = 1000  # 推理步数 (可以与训练时一致，保持最高质量)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==========================================
    # 2. 唤醒两大引擎 (装载权重)
    # ==========================================
    print("🚀 正在装载【第一阶段：物理无损解压引擎】...")
    autoencoder = SpectralAutoencoder(in_bands=28, latent_dim=LATENT_DIM).to(device)
    # 清洗 DataParallel 产生的 'module.' 前缀
    ae_state = {k.replace('module.', ''): v for k, v in torch.load(AUTOENCODER_WEIGHT, map_location=device).items()}
    autoencoder.load_state_dict(ae_state)
    autoencoder.eval()

    print("🚀 正在装载【第二阶段：边缘轻量化去噪引擎】...")
    unet = EdgeLightUNet(in_channels=LATENT_DIM, out_channels=LATENT_DIM).to(device)
    unet_state = {k.replace('module.', ''): v for k, v in torch.load(DIFFUSION_WEIGHT, map_location=device).items()}
    unet.load_state_dict(unet_state)
    unet.eval()

    scheduler = DDPMScheduler(num_train_timesteps=NUM_INFERENCE_STEPS, beta_schedule='linear')
    scheduler.set_timesteps(NUM_INFERENCE_STEPS)

    # ==========================================
    # 3. 见证奇迹的时刻：从纯噪声中生成
    # ==========================================
    print("\n🌌 开始时空去噪 (无中生有)...")
    # 初始状态：一团纯粹的 8 维高斯雪花噪声 [Batch=1, Channels=8, H=128, W=128]
    latents = torch.randn((1, LATENT_DIM, PATCH_SIZE, PATCH_SIZE)).to(device)

    with torch.no_grad():
        # 反向马尔可夫链：从 T=1000 倒退回 T=0
        for t in tqdm(scheduler.timesteps, desc="Denoising Progress"):
            # U-Net 预测这一步的噪声
            noise_pred = unet(latents, t.unsqueeze(0).to(device))
            # 调度器根据数学公式，把这一步的噪声从 latents 中剥离一点点
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        print("✨ 8 维端元分布图已生成完毕！")
        latents = (latents / 4.0) + 0.5
        
        
        # ★ 跨维解压：把干净的 8 维 Latent 喂给 Autoencoder 的解码器
        print("🧱 正在执行物理跨维解压 (8D -> 28D)...")
        generated_hsi = autoencoder.decoder(latents).squeeze(0) # 剥离 Batch 维度，变成 [28, 128, 128]

    # ==========================================
    # 4. 终极会审：计算顶会级跑分
    # ==========================================
    print("\n📏 正在计算评价指标 (请稍候，矩阵运算中)...")
    real_hsi = get_real_patch(REAL_DATA_PATH, patch_size=PATCH_SIZE).to(device)
    
    psnr_val = calculate_psnr(generated_hsi, real_hsi)
    ssim_val = calculate_ssim(generated_hsi, real_hsi)
    sam_val = calculate_sam(generated_hsi, real_hsi)
    fp_val = calculate_point_fidelity(generated_hsi, real_hsi)
    db_val = calculate_block_diversity(generated_hsi, real_hsi, block_size=16)

    print("\n🏆 ============ 最终生成性能报告 ============")
    print(f"✅ PSNR (越大越好): {psnr_val.item():.2f} dB")
    print(f"✅ SSIM (越大越好): {ssim_val:.4f}")
    print(f"✅ SAM  (越小越好): {sam_val.item():.4f} Degrees")
    print(f"🔥 Point Fidelity (F_p): {fp_val.item():.4f} (HUD 论文专属)")
    print(f"🔥 Block Diversity (D_b): {db_val.item():.4f} (HUD 论文专属)")
    print("=============================================\n")

    # ==========================================
    # 5. 可视化对比保存
    # ==========================================
    print("🎨 正在生成伪彩色对比图...")
    gen_rgb = extract_rgb(generated_hsi)
    real_rgb = extract_rgb(real_hsi)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Real HSI Patch")
    plt.imshow(real_rgb)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Generated HSI (Latent Diffusion)")
    plt.imshow(gen_rgb)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig("diffusion_generation_result.png", dpi=300)
    print("📸 图像已保存至 'diffusion_generation_result.png'。快去看看你的网络梦到了什么！")

if __name__ == "__main__":
    main()