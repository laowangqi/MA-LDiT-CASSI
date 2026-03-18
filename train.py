import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm  # 用于显示超酷的进度条

# ==========================================
# 导入我们之前写好的三大核心模块
# ==========================================
from datasets import CAVEMatDataset
from model import SpectralAutoencoder
from loss import HSILoss

def main():
    # ==========================================
    # 1. 超参数设置 (Hyperparameters)
    # ==========================================
    # ★ 请务必确保这里的路径指向你真实的 scene01.mat 所在文件夹！
    DATA_DIR = './CAVE_512_28' 
    SAVE_DIR = './checkpoints' # 模型权重保存的文件夹
    
    # 你的双 4090 显存共计 48GB，火力极其充裕，Batch Size 可以大胆开到 32 或 64
    BATCH_SIZE = 128  
    LR = 1e-4           # 初始学习率 (Adam 优化器的经典开局)
    EPOCHS = 2000       # 训练轮数
    PATCH_SIZE = 128    # 随机裁剪的尺寸 (保持高频空间细节)
    LATENT_DIM = 8      # 核心目标：将 28 个波段狠狠压缩到的本征维度
    
    # 如果保存权重的文件夹不存在，则自动创建
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ==========================================
    # 2. 启动“自动喂料机” (DataLoader)
    # ==========================================
    print("⏳ 正在扫描并加载 CAVE 数据集...")
    train_dataset = CAVEMatDataset(data_dir=DATA_DIR, patch_size=PATCH_SIZE, is_train=True)
    
    # num_workers=8 表示开启 8 个 CPU 线程去疯狂读硬盘切图，保证喂图速度能跟上双 4090 的计算速度
    # pin_memory=True 可以加快数据从 CPU 内存转移到 GPU 显存的速度
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=8, 
        pin_memory=True
    )
    print(f"✅ 数据加载完毕！每个 Epoch 将训练 {len(train_loader)} 个 Batch。")

    # ==========================================
    # 3. 组装“降维加工厂”和“质检员”
    # ==========================================
    # 实例化自编码器 (28 维降到 4 维)
    model = SpectralAutoencoder(in_bands=28, latent_dim=LATENT_DIM)
    
    # ★ 针对你双 4090 的核心优化：开启多卡数据并行！
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1:
        print(f"🚀 绝佳火力：检测到 {torch.cuda.device_count()} 张 GPU，开启 DataParallel 多卡并行训练！")
        # 这行代码会在底层自动把 Batch=32 的数据平分成两份 (每张卡 16 张图) 并发计算
        model = torch.nn.DataParallel(model) 
    
    # 将模型搬运到 GPU 上
    model = model.to(device)

    # 实例化我们手写的 MSE + SAM 联合损失函数，并搬到 GPU
    criterion = HSILoss(alpha=1.0).to(device)
    
    # 设置优化器
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # ==========================================
    # 4. 开启“炼丹”大循环 (Training Loop)
    # ==========================================
    print("🔥 炼丹炉点火，开始训练！\n" + "="*50)
    
    for epoch in range(1, EPOCHS + 1):
        model.train() # 切换到训练模式
        epoch_loss = 0.0
        
        # 使用 tqdm 包装 train_loader，生成动态进度条
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{EPOCHS}]")
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            # 将输入数据和目标真值搬运到 GPU 显存上
            inputs = inputs.to(device)
            targets = targets.to(device)

            # 第一步：梯度清零 (PyTorch 默认会累加梯度，所以每次必须清零)
            optimizer.zero_grad()

            # 第二步：前向传播 (让模型尝试自我压缩并复原)
            outputs, latent_map = model(inputs)

            # 第三步：计算联合 Loss (L1 保证空间清晰度 + SAM 保证光谱不畸变)
            loss = criterion(outputs, targets)

            # 第四步：反向传播 (计算每个参数的梯度)
            loss.backward()

            # 第五步：优化器走一步 (根据梯度更新网络权重)
            optimizer.step()

            # 累加 Loss 用于计算 Epoch 平均值
            epoch_loss += loss.item()
            
            # 实时更新进度条右侧的 Loss 显示
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})

        # 计算并打印这个 Epoch 的平均 Loss
        avg_loss = epoch_loss / len(train_loader)
        print(f"📊 Epoch [{epoch}/{EPOCHS}] 训练完成 | 平均联合 Loss: {avg_loss:.6f}")

        # ==========================================
        # 5. 保存模型权重 (Checkpoint)
        # ==========================================
        # 每隔 10 个 Epoch，或者跑到最后一个 Epoch 时，保存一次模型
        if epoch % 10 == 0 or epoch == EPOCHS:
            # ⚠️ 避坑指南：如果用了 DataParallel，模型外面会套一层 'module'
            # 必须用 model.module.state_dict() 保存，否则以后单卡加载时会报错匹配不上字典 Key！
            state_dict = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
            
            save_path = os.path.join(SAVE_DIR, f"spectral_autoencoder_ep{epoch}.pth")
            torch.save(state_dict, save_path)
            print(f"💾 模型权重已安全保存至: {save_path}\n" + "-"*50)

if __name__ == "__main__":
    main()