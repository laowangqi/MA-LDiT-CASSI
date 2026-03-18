import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# 导入你的模型
from model import SpectralAutoencoder
from unet import EdgeLightUNet
from diffusers import DDPMScheduler
from inference import get_real_patch  # 直接复用你 inference.py 里的读取函数

def main():
    # ==========================================
    # 1. 路径配置 (请确保与 inference.py 一致)
    # ==========================================
    AUTOENCODER_WEIGHT = './checkpoints/spectral_autoencoder_ep1200.pth' 
    DIFFUSION_WEIGHT = './checkpoints_diffusion/diffusion_unet_ep1000.pth' # 这里换成你刚才保存的 1000 epoch 权重也可以
    REAL_DATA_PATH = './CAVE_512_28/scene25.mat' 
    
    LATENT_DIM = 8
    PATCH_SIZE = 128
    NUM_INFERENCE_STEPS = 1000
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==========================================
    # 2. 装载模型 (极速流)
    # ==========================================
    print("🚀 正在装载边缘轻量化引擎...")
    autoencoder = SpectralAutoencoder(in_bands=28, latent_dim=LATENT_DIM).to(device)
    ae_state = {k.replace('module.', ''): v for k, v in torch.load(AUTOENCODER_WEIGHT, map_location=device).items()}
    autoencoder.load_state_dict(ae_state)
    autoencoder.eval()

    unet = EdgeLightUNet(in_channels=LATENT_DIM, out_channels=LATENT_DIM).to(device)
    unet_state = {k.replace('module.', ''): v for k, v in torch.load(DIFFUSION_WEIGHT, map_location=device).items()}
    unet.load_state_dict(unet_state)
    unet.eval()

    scheduler = DDPMScheduler(num_train_timesteps=NUM_INFERENCE_STEPS, beta_schedule='linear')
    scheduler.set_timesteps(NUM_INFERENCE_STEPS)

    # ==========================================
    # 3. 生成 28 维高光谱数据
    # ==========================================
    print("🌌 正在无中生有提取物理光谱...")
    latents = torch.randn((1, LATENT_DIM, PATCH_SIZE, PATCH_SIZE)).to(device)
    with torch.no_grad():
        for t in tqdm(scheduler.timesteps, desc="去噪中"):
            noise_pred = unet(latents, t.unsqueeze(0).to(device))
            latents = scheduler.step(noise_pred, t, latents).prev_sample
        
        # 逆向解压缩放 (你之前加的救命代码)
        latents = (latents / 4.0) + 0.5 
        generated_hsi = autoencoder.decoder(latents).squeeze(0).cpu().numpy()

    # 读取真实图像用于对比
    real_hsi = get_real_patch(REAL_DATA_PATH, patch_size=PATCH_SIZE).cpu().numpy()

    # ==========================================
    # 4. 核心：提取并绘制光谱曲线
    # ==========================================
    print("📈 正在绘制 28 维物理反射率曲线...")
    
    # 随机在 128x128 的图里挑 3 个坐标点
    np.random.seed(42) # 固定随机种子，方便复现
    coords = [(np.random.randint(0, PATCH_SIZE), np.random.randint(0, PATCH_SIZE)) for _ in range(3)]
    
    plt.figure(figsize=(10, 6))
    
    colors = ['#FF9999', '#66B2FF', '#99FF99'] # 为生成的曲线选几个好看的颜色
    
    # 画出真实图像的光谱 (作为基准参考)
    for i, (r, c) in enumerate(coords):
        real_curve = real_hsi[:, r, c]
        plt.plot(range(1, 29), real_curve, color='gray', linestyle='--', alpha=0.5, 
                 label='Real Spectrum (Reference)' if i == 0 else "")
                 
    # 画出生成图像的光谱
    for i, (r, c) in enumerate(coords):
        gen_curve = generated_hsi[:, r, c]
        plt.plot(range(1, 29), gen_curve, color=colors[i], linewidth=2.5, 
                 label=f'Generated Pixel {i+1}')

    plt.title('Hyperspectral Signature Curves: Generated vs Real (28 Bands)', fontsize=14, pad=15)
    plt.xlabel('Spectral Band Index (1 to 28)', fontsize=12)
    plt.ylabel('Reflectance Value', fontsize=12)
    
    # 设置网格和图例
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='upper right', fontsize=10)
    plt.xlim(1, 28)
    
    # 论文级排版优化
    plt.tight_layout()
    plt.savefig('spectral_curves_proof.png', dpi=300)
    print("📸 铁证已生成！请查看根目录下的 'spectral_curves_proof.png'")

if __name__ == "__main__":
    main()