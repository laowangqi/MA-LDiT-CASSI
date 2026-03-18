import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# 导入你刚刚手搓的微型 U-Net 和 数据集
from unet import EdgeLightUNet
from latent_dataset import LatentDataset

# ★ 直接调包：HuggingFace 的官方工业级去噪调度器
from diffusers import DDPMScheduler

def main():
    # ==========================================
    # 1. 实验超参数配置 (为发论文优化)
    # ==========================================
    DATA_DIR = './cave_latents_8d'      # 刚才提取好的 8 维弹药库
    SAVE_DIR = './checkpoints_diffusion' # 权重保存路径
    BATCH_SIZE = 64                     # 潜空间非常小，Batch Size 可以放心开大
    EPOCHS = 1000                       # Diffusion 训练需要较多 Epoch
    LR = 2e-4
    NUM_TRAIN_TIMESTEPS = 1000          # 标准的 1000 步马尔可夫链
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ==========================================
    # 2. 核心组件初始化
    # ==========================================
    print("🚀 正在组装边缘轻量化 Latent Diffusion 训练管线...")
    
    # a. 加载内存级极速数据集
    dataset = LatentDataset(data_dir=DATA_DIR, patch_size=128, is_train=True)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    # b. 唤醒我们的微型去噪引擎 (4.6M 参数量)
    model = EdgeLightUNet(in_channels=8, out_channels=8).to(device)
    
    # 如果有双 4090，直接开启多卡数据并行，榨干算力！
    if torch.cuda.device_count() > 1:
        print(f"🔥 检测到 {torch.cuda.device_count()} 张 GPU，开启 DataParallel 火力全开！")
        model = torch.nn.DataParallel(model)
        
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    # c. ★ 调包侠的终极武器：官方 DDPM 调度器
    # 它会自动帮你算好所有的 alpha, beta，以及复杂的前向加噪公式
    noise_scheduler = DDPMScheduler(num_train_timesteps=NUM_TRAIN_TIMESTEPS, beta_schedule='linear')

    # ==========================================
    # 3. 正式炼丹 (Training Loop)
    # ==========================================
    print("🔥 点火！开始训练...")
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        
        # 进度条
        pbar = tqdm(dataloader, desc=f"Epoch [{epoch}/{EPOCHS}]")
        
        for batch in pbar:
            # 拿到 8 维干净的特征图 x_0
            clean_latents = batch.to(device)
            b = clean_latents.shape[0]
            
            clean_latents = (clean_latents - 0.5) * 4.0
            # 1. 为每张图生成纯高斯雪花噪声
            noise = torch.randn_like(clean_latents)
            

            # 2. 为每张图随机抽取一个时间步 t (0 到 999 之间)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (b,), device=device).long()
            
            # 3. ★ 调包神技：一步到位给原图加上对应 t 时刻的噪声，得到 x_t
            noisy_latents = noise_scheduler.add_noise(clean_latents, noise, timesteps)
            
            # 4. 让 U-Net 观察脏图 x_t 和时间 t，猜猜刚才加了什么噪声
            noise_pred = model(noisy_latents, timesteps)
            
            # 5. 算 MSE Loss 并反向传播
            loss = F.mse_loss(noise_pred, noise)
            
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪 (防爆显存/梯度爆炸，发论文提分的实用 trick)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) 
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"📊 Epoch [{epoch}/{EPOCHS}] 训练完成 | 平均 Loss: {avg_loss:.6f}")
        
        # 每 100 个 Epoch 保存一次权重
        if epoch % 100 == 0:
            save_path = os.path.join(SAVE_DIR, f"diffusion_unet_ep{epoch}.pth")
            # 兼容 DataParallel 的保存方式
            torch.save(model.module.state_dict() if hasattr(model, 'module') else model.state_dict(), save_path)
            print(f"💾 权重已保存至: {save_path}")

if __name__ == "__main__":
    main()