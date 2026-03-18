import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import scipy.io as sio

class CAVEMatDataset(Dataset):
    def __init__(self, data_dir, patch_size=128, is_train=True):
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.is_train = is_train
        
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.mat')]
        self.file_list.sort()
        
        # ==========================================
        # 👑 性能王牌：内存预加载 (In-Memory Caching)
        # ==========================================
        self.all_data = [] # 用于在内存中存放所有高光谱矩阵
        
        print(f"⏳ 正在将 {len(self.file_list)} 个场景全部加载到物理内存中，请稍候...")
        for f in self.file_list:
            file_path = os.path.join(self.data_dir, f)
            mat_dict = sio.loadmat(file_path)
            data_key = [k for k in mat_dict.keys() if not k.startswith('__')][0]
            
            # 读取数据
            hsi_data = mat_dict[data_key].astype(np.float32)
            
            # 👑 内功心法修复：在整图级别进行全局归一化
            # 加 1e-8 防止除以 0
            hsi_data = hsi_data / (np.max(hsi_data) + 1e-8) 
            
            # 把归一化好的干净 3D 矩阵塞进内存列表
            self.all_data.append(hsi_data)
            
        print("✅ 预加载完成！彻底告别硬盘 I/O 瓶颈！")

    def __len__(self):
        return len(self.file_list) * 20 if self.is_train else len(self.file_list)

    def __getitem__(self, idx):
        file_idx = idx % len(self.file_list)
        
        # ==========================================
        # 直接从内存 (RAM) 列表中极速提取数据，硬盘零开销！
        # ==========================================
        hsi_data = self.all_data[file_idx]
        H, W, C = hsi_data.shape
        
        # 随机裁剪 (代码依然没变，但速度极快)
        if self.is_train:
            r = random.randint(0, H - self.patch_size)
            c = random.randint(0, W - self.patch_size)
        else:
            r = (H - self.patch_size) // 2
            c = (W - self.patch_size) // 2
            
        patch = hsi_data[r : r + self.patch_size, c : c + self.patch_size, :]
        
        # 注意：这里已经删除了原本错误的“局部最大值归一化”代码！
        
        # 转换为 Tensor: [H, W, C] -> [C, H, W]
        patch_tensor = torch.from_numpy(patch).permute(2, 0, 1)
        
        return patch_tensor, patch_tensor
# 测试运行
if __name__ == "__main__":
    # 请把这里的路径换成你存放 scene01.mat 的真实路径！
    dataset = CAVEMatDataset(data_dir='./CAVE_512_28/', patch_size=128)
    print("代码已就绪，随时可以接入你的 cave_512_28 文件夹！")