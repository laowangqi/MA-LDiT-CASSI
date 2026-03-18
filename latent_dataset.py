import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset

class LatentDataset(Dataset):
    def __init__(self, data_dir='./cave_latents_8d', patch_size=128, is_train=True):
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.is_train = is_train
        
        # 扫描所有的 .npy 文件
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
        self.file_list.sort()
        
        # 内存预加载：.npy 文件非常小，全部读进内存，彻底打通 I/O 瓶颈
        self.all_latents = []
        for f in self.file_list:
            file_path = os.path.join(self.data_dir, f)
            # 加载 8 维特征图 [8, H, W] 或 [H, W, 8] 取决于你保存时的形状
            # 咱们在 extract 时存的是 [8, 512, 512]
            latent_map = np.load(file_path).astype(np.float32) 
            self.all_latents.append(latent_map)

    def __len__(self):
        # 依然使用 Epoch 放大法，增加随机裁剪的样本次数
        return len(self.file_list) * 50 if self.is_train else len(self.file_list)

    def __getitem__(self, idx):
        file_idx = idx % len(self.file_list)
        latent = self.all_latents[file_idx] # 形状 [8, 512, 512]
        
        C, H, W = latent.shape
        
        # 随机裁剪
        if self.is_train:
            r = random.randint(0, H - self.patch_size)
            c = random.randint(0, W - self.patch_size)
        else:
            r = (H - self.patch_size) // 2
            c = (W - self.patch_size) // 2
            
        patch = latent[:, r : r + self.patch_size, c : c + self.patch_size]
        
        # 转换为 Tensor，Diffusion 模型的输入就是它！
        return torch.from_numpy(patch)