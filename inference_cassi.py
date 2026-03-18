import os
import torch
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from diffusers import DDPMScheduler
from tqdm import tqdm

# 导入你的模块
from model import SpectralAutoencoder
from network_ma_ldit import MA_LDiT

def cassi_forward_model(hsi, mask, step=2):
    """ CASSI 物理仿真 (用于生成测试用的 y) """
    C, H, W = hsi.shape
    masked_hsi = hsi * mask.unsqueeze(0)
    W_disp = W + step * (C - 1)
    y = torch.zeros((H, W_disp), dtype=torch.float32, device=hsi.device)
    for i in range(C):
        y[:, i * step : i * step + W] += masked_hsi[i, :, :]
    return y.unsqueeze(0).unsqueeze(0), mask.unsqueeze(0).unsqueeze(0) # [1, 1, H, W_disp], [1, 1, H, W]

def main():
    # ==========================================
    # 1. 测试环境与权重配置
    # ==========================================
    TEST_FILE = './CAVE_512_28/scene01.mat' # 拿一张图来测试 (你可以换成没参与训练的图)
    AE_WEIGHT = './checkpoints/spectral_autoencoder_ep1200.pth'
    DIFFUSION_WEIGHT = './checkpoints_ma_ldit/ma_ldit_latest.pth' # 读取最新断点
    
    PATCH_SIZE = 256
    STEP = 2
    LATENT_DIM = 8
    NUM_INFERENCE_STEPS = 1000 # 也可以用 DDIM 设为 50 步加速，但 DDPM 1000步质量最高
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 正在启动空天边缘智能 CASSI 实时解译引擎... 计算设备: {device}")

    # ==========================================
    # 2. 装载双引擎 (Autoencoder + MA-LDiT)
    # ==========================================
    print("🛡️ 装载第一阶段物理透镜 (Decoder)...")
    autoencoder = SpectralAutoencoder(in_bands=28, latent_dim=LATENT_DIM).to(device)
    ae_state = {k.replace('module.', ''): v for k, v in torch.load(AE_WEIGHT, map_location=device).items()}
    autoencoder.load_state_dict(ae_state)
    autoencoder.eval()

    print("⚔️ 装载 MA-LDiT 掩膜感知扩散引擎...")
    model = MA_LDiT(latent_dim=LATENT_DIM).to(device)
    checkpoint = torch.load(DIFFUSION_WEIGHT, map_location=device)
    # 兼容 DataParallel 训练保存的权重
    ldit_state = {k.replace('module.', ''): v for k, v in checkpoint['model_state_dict'].items()}
    model.load_state_dict(ldit_state)
    model.eval()

    scheduler = DDPMScheduler(num_train_timesteps=NUM_INFERENCE_STEPS, beta_schedule='linear')
    scheduler.set_timesteps(NUM_INFERENCE_STEPS)

    # ==========================================
    # 3. 制造测试题 (生成 y 和 mask)
    # ==========================================
    print("📝 正在生成 CASSI 物理压缩测量数据...")
    mat_dict = sio.loadmat(TEST_FILE)
    data_key = [k for k in mat_dict.keys() if not k.startswith('_')][0]
    hsi_full = mat_dict[data_key]
    if hsi_full.shape[2] == 28:
        hsi_full = np.transpose(hsi_full, (2, 0, 1))
    hsi_full = hsi_full.astype(np.float32) / hsi_full.max()
    
    # 截取中心 256x256 区域作为 Ground Truth
    C, H, W = hsi_full.shape
    r, c = (H - PATCH_SIZE) // 2, (W - PATCH_SIZE) // 2
    gt_hsi = torch.from_numpy(hsi_full[:, r:r+PATCH_SIZE, c:c+PATCH_SIZE]).to(device)
    
    # 生成 Mask 并进行正向压缩
    torch.manual_seed(42) # 固定随机种子以便复现
    raw_mask = torch.randint(0, 2, (PATCH_SIZE, PATCH_SIZE), dtype=torch.float32, device=device)
    y, mask = cassi_forward_model(gt_hsi, raw_mask, step=STEP)
    print(f"   -> Ground Truth 维度: {gt_hsi.shape}")
    print(f"   -> 2D 观测图 y 维度: {y.shape}")

    # ==========================================
    # 4. 终极反演：条件去噪生成 (Conditional Denoising)
    # ==========================================
    print("🌌 开始在潜空间进行掩膜感知逆向反演...")
    # 从纯高斯噪声开始
    z_t = torch.randn(1, LATENT_DIM, PATCH_SIZE, PATCH_SIZE, device=device)
    
    with torch.no_grad():
        for t in tqdm(scheduler.timesteps, desc="解译进度"):
            # MA-LDiT 紧紧盯着 y 和 mask，一步步消除潜空间噪声
            noise_pred = model(z_t, t.unsqueeze(0).to(device), y, mask)
            z_t = scheduler.step(noise_pred, t, z_t).prev_sample

        # 逆向缩放 (训练时 * 4.0，现在 / 4.0)
        z_0 = (z_t / 4.0) + 0.5
        
        # 通过解码器彻底解压回 28 维
        pred_hsi = autoencoder.decoder(z_0).squeeze(0)
        pred_hsi = torch.clamp(pred_hsi, 0.0, 1.0) # 限制到物理合理区间

    # ==========================================
    # 5. 顶会跑分：计算 PSNR 和 SSIM
    # ==========================================
    gt_np = gt_hsi.cpu().numpy()
    pred_np = pred_hsi.cpu().numpy()
    
    psnr_val = compare_psnr(gt_np, pred_np, data_range=1.0)
    # 对多通道图像计算 SSIM，需要指定 channel_axis
    ssim_val = compare_ssim(gt_np, pred_np, data_range=1.0, channel_axis=0)
    
    print("\n" + "="*50)
    print("🏆 边缘智能解译跑分结果 🏆")
    print(f"   PSNR (峰值信噪比): {psnr_val:.2f} dB")
    print(f"   SSIM (结构相似性): {ssim_val:.4f}")
    print("="*50)

    # ==========================================
    # 6. 可视化输出
    # ==========================================
    band_idx = 14 # 随便选一个波段展示
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title(f"Ground Truth (Band {band_idx})")
    plt.imshow(gt_np[band_idx], cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("CASSI 2D Measurement (y)")
    plt.imshow(y.squeeze().cpu().numpy(), cmap='viridis')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title(f"MA-LDiT Reconstruction (PSNR: {psnr_val:.2f})")
    plt.imshow(pred_np[band_idx], cmap='gray')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('cassi_reconstruction_result.png', dpi=300)
    print("📸 重建对比图已保存为 'cassi_reconstruction_result.png'")

if __name__ == "__main__":
    main()