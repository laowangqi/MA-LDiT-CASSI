import os
import torch
import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset, DataLoader

class CASSIDataset(Dataset):
    def __init__(self, data_dir, patch_size=128, epoch_size=10000, step=1):
        """
        CASSI 重型训练数据集 (内存常驻 + 动态物理仿真)
        :param data_dir: 存放 CAVE .mat 文件的文件夹路径
        :param patch_size: 裁剪的 3D 图块大小 (默认 128x128)
        :param epoch_size: 虚拟的 Epoch 长度 (因为是随机裁剪，我们自己定义跑多少次算一个 epoch)
        :param step: 棱镜的色散平移步长
        """
        super().__init__()
        self.patch_size = patch_size
        self.epoch_size = epoch_size
        self.step = step
        self.hsi_data_list = []
        
        print(f"🗄️ 正在将 {data_dir} 的高光谱数据全量载入内存，彻底打爆 I/O 瓶颈...")
        # 遍历读取所有 .mat 文件
        for file in os.listdir(data_dir):
            if file.endswith('.mat'):
                file_path = os.path.join(data_dir, file)
                # 假设你的变量名叫 'hsi' 或者 'data'，请根据实际情况修改
                mat_dict = sio.loadmat(file_path)
                # 寻找包含数据的 key (通常不是 '__header__' 这些)
                data_key = [k for k in mat_dict.keys() if not k.startswith('_')][0]
                hsi = mat_dict[data_key]  # 形状通常是 [H, W, C] 或 [C, H, W]
                
                # 统一转换为 [C, H, W] 的 PyTorch 格式格式，并转为 float32
                if hsi.shape[2] == 28 or hsi.shape[2] == 31: # 如果通道在最后
                    hsi = np.transpose(hsi, (2, 0, 1))
                
                # 归一化到 [0, 1] 区间
                hsi = hsi.astype(np.float32)
                if hsi.max() > 1.0:
                    hsi = hsi / hsi.max()
                    
                self.hsi_data_list.append(torch.from_numpy(hsi))
                
        self.num_images = len(self.hsi_data_list)
        print(f"✅ 成功载入 {self.num_images} 张高光谱原图！准备就绪。")

    def __len__(self):
        # 由于我们是动态随机裁剪，数据集的“大小”可以由我们自己定义
        return self.epoch_size

    def __getitem__(self, idx):
        # 1. 随机抽一张大图
        img_idx = np.random.randint(0, self.num_images)
        hsi_full = self.hsi_data_list[img_idx]
        C, H, W = hsi_full.shape
        
        # 2. 随机空间裁剪 (Random Crop)
        r = np.random.randint(0, H - self.patch_size + 1)
        c = np.random.randint(0, W - self.patch_size + 1)
        hsi_patch = hsi_full[:, r:r+self.patch_size, c:c+self.patch_size] # [28, 128, 128]
        
        # 3. 动态生成物理掩膜 (Mask)
        # 论文里为了泛化性，每次 forward 都会随机生成掩膜 (或者从预设的几个固定掩膜中抽)
        mask = torch.randint(0, 2, (self.patch_size, self.patch_size), dtype=torch.float32)
        
        # 4. 实时物理压缩 (CASSI Forward Model)
        # 核心：掩膜遮挡 + 棱镜色散
        masked_hsi = hsi_patch * mask.unsqueeze(0)
        
        # 计算色散后的宽度
        W_disp = self.patch_size + self.step * (C - 1)
        measurement_y = torch.zeros((self.patch_size, W_disp), dtype=torch.float32)
        
        for i in range(C):
            measurement_y[:, i*self.step : i*self.step + self.patch_size] += masked_hsi[i, :, :]
            
        # 增加通道维度，为了后续进网络做卷积 [1, H, W_disp] 和 [1, H, W]
        measurement_y = measurement_y.unsqueeze(0)
        mask = mask.unsqueeze(0)
        
        # 极其完美地返回：目标3D图(x), 观测2D图(y), 物理掩膜(mask)
        return {'x': hsi_patch, 'y': measurement_y, 'mask': mask}

def get_cassi_dataloader(data_dir, batch_size=16, patch_size=128, epoch_size=5000, step=1, num_workers=4):
    """获取数据加载器"""
    dataset = CASSIDataset(data_dir, patch_size, epoch_size, step)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True # 锁页内存，加速向 GPU 拷贝
    )
    return dataloader

# ==========================================
# 测试代码 (直接运行此文件可验证)
# ==========================================
if __name__ == '__main__':
    # 假设你的 CAVE 数据在 './cave_512_28'
    TEST_DIR = './CAVE_512_28' 
    
    if os.path.exists(TEST_DIR):
        loader = get_cassi_dataloader(TEST_DIR, batch_size=4, patch_size=128,step=2)
        
        # 抽一个 Batch 看看长什么样
        batch = next(iter(loader))
        x = batch['x']
        y = batch['y']
        mask = batch['mask']
        
        print("\n🔥 DataLoader 测试成功！拿到的 Batch 维度如下：")
        print(f"🎯 Ground Truth 3D (x):   {x.shape}   -> (Batch, Bands, H, W)")
        print(f"📸 CASSI 2D 观测图 (y):   {y.shape}   -> (Batch, 1, H, W_disp) 注意宽度被色散拉长了！")
        print(f"🎭 物理编码掩膜 (mask):   {mask.shape}   -> (Batch, 1, H, W)")
    else:
        print(f"❌ 找不到数据目录 {TEST_DIR}，请检查路径。")