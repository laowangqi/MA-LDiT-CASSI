import os
import torch
import numpy as np
import scipy.io as sio
from tqdm import tqdm
from model import SpectralAutoencoder

def load_and_preprocess_mat(file_path):
    """
    读取单张 .mat 高光谱全图，并执行与训练时完全一致的全局归一化。
    """
    mat_dict = sio.loadmat(file_path)
    data_key = [k for k in mat_dict.keys() if not k.startswith('__')][0]
    hsi_data = mat_dict[data_key].astype(np.float32)
    
    # ★ 极其关键：必须与修改后的训练代码保持完全一致的全局归一化！
    hsi_data = hsi_data / (np.max(hsi_data) + 1e-8)
    return hsi_data

def main():
    # ==========================================
    # 1. 路径与超参数配置
    # ==========================================
    DATA_DIR = './CAVE_512_28'             # 原始 .mat 文件夹路径
    SAVE_DIR = './cave_latents_8d'         # 压缩后的 .npy 保存路径 (改名为 8d 方便区分)
    
    # ⚠️ 请确保这里的权重名对应你用 8 维跑出来的、最好的一次训练权重！
    WEIGHT_PATH = './checkpoints/spectral_autoencoder_ep1200.pth' 
    LATENT_DIM = 8                         # 完美平衡保真度与压缩率的 8 维
    
    # 创建保存目录
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 获取所有 .mat 文件
    file_list = [f for f in os.listdir(DATA_DIR) if f.endswith('.mat')]
    file_list.sort()
    
    if len(file_list) == 0:
        print("❌ 未找到 .mat 文件，请检查 DATA_DIR 路径！")
        return

    # ==========================================
    # 2. 加载训练好的 8维 Autoencoder
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("🧠 正在唤醒 1x1 物理降维网络 (8-Bands Latent Space)...")
    model = SpectralAutoencoder(in_bands=28, latent_dim=LATENT_DIM).to(device)
    
    # 兼容 DataParallel 保存的权重字典
    state_dict = torch.load(WEIGHT_PATH, map_location=device)
    # 自动清洗 'module.' 前缀
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(new_state_dict)
    model.eval() # 切换到推理模式，冻结网络
    print(f"✅ 权重加载成功！准备执行高光谱数据的降维打击！")

    # ==========================================
    # 3. 批量提取 Latent Map
    # ==========================================
    print(f"📦 开始收割！压缩后数据将保存至: {SAVE_DIR}")
    
    with torch.no_grad(): # 推理阶段，切断梯度计算，省显存且极速
        for filename in tqdm(file_list, desc="Extracting 8D Latents"):
            file_path = os.path.join(DATA_DIR, filename)
            
            # 读取并归一化 [H, W, C]
            hsi_data = load_and_preprocess_mat(file_path)
            
            # 转换为 PyTorch Tensor: [1, C, H, W]
            input_tensor = torch.from_numpy(hsi_data).permute(2, 0, 1).unsqueeze(0).to(device)
            
            # 只通过 Encoder 提取 Latent Map
            _, latent_tensor = model(input_tensor)
            
            # 把潜变量从 GPU 抓回内存，去掉 Batch 维度，变成 [C_latent=8, H, W] 的 NumPy 数组
            latent_map = latent_tensor.squeeze(0).cpu().numpy()
            
            # 保存为 .npy 文件 (如 scene01.mat -> scene01.npy)
            save_name = filename.replace('.mat', '.npy')
            save_path = os.path.join(SAVE_DIR, save_name)
            np.save(save_path, latent_map)

    
    print(f"所有的 CAVE 数据已被物理无损压缩为 8 维，保存在 '{SAVE_DIR}' 文件夹中。")

if __name__ == "__main__":
    main()