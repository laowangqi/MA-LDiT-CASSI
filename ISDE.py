
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random
"""
考虑到高光谱波段间存在极强的数据冗余，我通过 ISDE 模块剥离了冗余信息，
提取出最核心的物质丰度特征，这能极大降低后续生成模型的学习难度
"""
class CAVEDataset(Dataset):
    def __init__(self, data_dir, patch_size=128, is_train=True, augment=True):
        """
        data_dir: 存放 CAVE 数据集 (.npy 或 .mat) 的文件夹路径
        patch_size: 随机裁剪的图像块大小 (为了省显存，通常设为 64 或 128)
        is_train: 是否为训练集
        augment: 是否进行简单的数据增强
        """
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.is_train = is_train
        self.augment = augment
        
        # 假设数据已被预处理为 .npy 格式，形状为 (512, 512, 31)
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
        
        # 验证数据集是否为空
        if len(self.file_list) == 0:
            print("警告：未找到数据文件，请检查 data_dir 路径。")

    def __len__(self):
        # 核心技巧：因为 CAVE 只有 32 张图，如果不做处理，一个 Epoch 瞬间就跑完了。
        # 我们通过人为放大 __len__，让 DataLoader 在一个 Epoch 内多次随机采样不同区域。
        return len(self.file_list) * 20 if self.is_train else len(self.file_list)

    def __getitem__(self, idx):
        # 取余数操作，确保索引不越界
        file_idx = idx % len(self.file_list)
        file_path = os.path.join(self.data_dir, self.file_list[file_idx])
        
        # 读取高光谱数据，假设原始维度为 [H, W, C]，即 [512, 512, 31]
        hsi_data = np.load(file_path).astype(np.float32)
        H, W, C = hsi_data.shape
        
        # ==========================================
        # 1. 随机裁剪 (Random Cropping) - 节省显存的利器
        # ==========================================
        if self.is_train:
            # 随机生成裁剪框的左上角坐标
            r = random.randint(0, H - self.patch_size)
            c = random.randint(0, W - self.patch_size)
        else:
            # 测试时采用中心裁剪
            r = (H - self.patch_size) // 2
            c = (W - self.patch_size) // 2
            
        # 切片截取图像块，形状变为 [patch_size, patch_size, 31]
        patch = hsi_data[r : r + self.patch_size, c : c + self.patch_size, :]
        
        # ==========================================
        # 2. 数据标准化 (Normalization)
        # ==========================================
        # 高光谱图像的动态范围往往很大，必须归一化到 [0, 1] 区间，否则模型极难收敛
        # 为了严谨，建议在预处理阶段算出整个数据集的全局 Max 进行除法。
        # 这里为了演示，采用简单的局部最大值归一化：
        patch_max = np.max(patch)
        if patch_max > 0:
            patch = patch / patch_max

        # ==========================================
        # 3. 维度转换以适配 PyTorch
        # ==========================================
        # 深度学习中卷积层的标准输入是 [Channels, Height, Width]
        # 把 [128, 128, 31] 变成 [31, 128, 128]
        patch_tensor = torch.from_numpy(patch).permute(2, 0, 1)
        
        # 我们在训练 Autoencoder，目标就是自己重建自己，
        # 所以网络输入和真值 (Target) 都是同一个 patch_tensor
        return patch_tensor, patch_tensor

# --- 测试 DataLoader 流水线 ---
if __name__ == "__main__":
    # 假设你在同级目录下建了一个文件夹叫 'cave_npy_data' 并放了数据
    # dataset = CAVEDataset(data_dir='./cave_npy_data', patch_size=128, is_train=True)
    
    # 为了演示直接运行，我们制造一个虚拟的数据集环境
    os.makedirs('./dummy_cave', exist_ok=True)
    np.save('./dummy_cave/scene1.npy', np.random.rand(512, 512, 31))
    
    dataset = CAVEDataset(data_dir='./dummy_cave', patch_size=128, is_train=True)
    
    # 实例化 DataLoader
    # 在双 4090 上，可以把 batch_size 开大一点，num_workers 可以设为 4 或 8 以加速数据读取
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    # 抓取一个 Batch 的数据看看
    for inputs, targets in dataloader:
        print(f"输入 Autoencoder 的 Tensor 维度: {inputs.shape}")
        print(f"Autoencoder 需要拟合的 Target 维度: {targets.shape}")
        break  # 只看第一个 batch
