import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from diffusers import DDPMScheduler

# 导入你的模块 (请确保文件名和类名与你本地一致)
from dataset_cassi import get_cassi_dataloader
from model import SpectralAutoencoder  # 你之前写的第一阶段自编码器
from network_ma_ldit import MA_LDiT  # 我们刚才写的终极架构

def main():
    # ==========================================
    # 1. 顶会级实验配置 (The Baseline Setting)
    # ==========================================
    DATA_DIR = './CAVE_512_28'            # CAVE 数据集路径
    AE_WEIGHT = './checkpoints/spectral_autoencoder_ep1200.pth' # 第一阶段冻结的权重
    SAVE_DIR = './checkpoints_ma_ldit'    # 新架构的保存路径
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 🌟 断点续训配置 (Resume Training)
    RESUME_TRAINING = True  # 设置为 True 开启断点续训检测
    RESUME_CHECKPOINT = os.path.join(SAVE_DIR, 'ma_ldit_latest.pth') # 默认读取最新的断点

    # 物理与空间参数 (祖宗之法)
    PATCH_SIZE = 256
    STEP = 2
    LATENT_DIM = 8
    
    # 训练超参数
    BATCH_SIZE = 2      
    NUM_EPOCHS = 1000
    LR = 1e-4
    NUM_TIMESTEPS = 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 正在启动 MA-LDiT 重装炼丹炉！计算引擎: {device}")

    # ==========================================
    # 2. 装载数据管道
    # ==========================================
    dataloader = get_cassi_dataloader(
        DATA_DIR, 
        batch_size=BATCH_SIZE, 
        patch_size=PATCH_SIZE, 
        step=STEP, 
        epoch_size=2000 # 每一轮虚拟跑 2000 个 iteration
    )

    # ==========================================
    # 3. 部署模型矩阵 (一冻一动)
    # ==========================================
    print("🛡️ 正在装载并冻结第一阶段物理透镜 (Spectral Autoencoder)...")
    autoencoder = SpectralAutoencoder(in_bands=28, latent_dim=LATENT_DIM).to(device)
    ae_state = {k.replace('module.', ''): v for k, v in torch.load(AE_WEIGHT, map_location=device).items()}
    autoencoder.load_state_dict(ae_state)
    autoencoder.eval() 
    for param in autoencoder.parameters():
        param.requires_grad = False 

    print("⚔️ 正在装载核心火力：MA-LDiT 掩膜感知扩散引擎...")
    model = MA_LDiT(latent_dim=LATENT_DIM).to(device)
    if torch.cuda.device_count() > 1:
        print(f"🚀 侦测到 {torch.cuda.device_count()} 张显卡，启动 DataParallel 分布式火力！")
        model = nn.DataParallel(model)

    # ==========================================
    # 4. 优化器与调度器
    # ==========================================
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    noise_scheduler = DDPMScheduler(num_train_timesteps=NUM_TIMESTEPS, beta_schedule='linear')
    criterion = nn.MSELoss()

    # ==========================================
    # 🌟 4.5 断点抢救与恢复 (The Resume Logic)
    # ==========================================
    start_epoch = 1
    if RESUME_TRAINING and os.path.exists(RESUME_CHECKPOINT):
        print(f"🔄 检测到断点文件，正在恢复训练进度: {RESUME_CHECKPOINT}")
        checkpoint = torch.load(RESUME_CHECKPOINT, map_location=device)
        
        # 恢复模型权重 (兼容 DataParallel)
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
            
        # 恢复优化器动量状态
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 恢复 Epoch 进度
        start_epoch = checkpoint['epoch'] + 1
        print(f"✅ 断点恢复成功！将直接从第 {start_epoch} 轮开始狂飙...")
    else:
        print("🌱 未检测到可用断点，将从头开始训练 (Epoch 1)。")

    # ==========================================
    # 5. 开启史诗级训练循环
    # ==========================================
    print("==================================================")
    print(f"🎯 物理设定: 空间 {PATCH_SIZE}x{PATCH_SIZE} | 波段 28 | 色散步长 {STEP}")
    print(f"🎯 观测图 (y) 宽度将被色散拉扯至: {PATCH_SIZE + STEP * (28 - 1)}")
    print("==================================================")

    # 注意这里的 range 起点改成了 start_epoch
    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f"Epoch [{epoch}/{NUM_EPOCHS}]")
        for batch in pbar:
            x = batch['x'].to(device)       
            y = batch['y'].to(device)       
            mask = batch['mask'].to(device) 

            with torch.no_grad():
                z_0 = autoencoder.encoder(x) 
                z_0 = (z_0 - 0.5) * 4.0 

            B = z_0.shape[0]

            noise = torch.randn_like(z_0)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (B,), device=device).long()
            z_t = noise_scheduler.add_noise(z_0, noise, timesteps)

            optimizer.zero_grad()
            noise_pred = model(z_t, timesteps, y, mask)
            
            loss = criterion(noise_pred, noise)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(dataloader)
        print(f"📊 Epoch [{epoch}/{NUM_EPOCHS}] 训练完成 | 平均 Loss: {avg_loss:.6f}")

        # ==========================================
        # 🌟 6. 工业级断点保存机制
        # ==========================================
        # 将进度打包成字典
        checkpoint_dict = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss
        }

        # 机制 A: 每跑完 1 轮，覆盖保存一个 "最新断点" (防断电神器)
        latest_path = os.path.join(SAVE_DIR, 'ma_ldit_latest.pth')
        torch.save(checkpoint_dict, latest_path)

        # 机制 B: 每 50 轮，留存一个 "历史节点" (用于后期回滚或查阅)
        if epoch % 50 == 0:
            save_path = os.path.join(SAVE_DIR, f'ma_ldit_ep{epoch}.pth')
            torch.save(checkpoint_dict, save_path)
            print(f"💾 历史核心权重已归档至: {save_path}")

if __name__ == "__main__":
    main()