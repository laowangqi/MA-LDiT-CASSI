import torch
import numpy as np
import matplotlib.pyplot as plt

def generate_random_mask(H, W, device='cpu'):
    """
    生成物理编码掩膜 (Coded Aperture Mask)
    CASSI 通常使用二值掩膜 (0透光, 1遮挡)，透光率一般在 50% 左右。
    """
    # 生成 0 和 1 的随机矩阵
    mask = torch.randint(0, 2, (H, W), dtype=torch.float32, device=device)
    return mask

def cassi_forward_model(hsi, mask, step=1):
    """
    CASSI 正向物理仿真核心引擎
    :param hsi: 输入的 3D 高光谱图像，形状 [C, H, W]
    :param mask: 物理掩膜，形状 [H, W]
    :param step: 棱镜的色散步长 (默认每个波段平移 1 个像素)
    :return: 2D 压缩测量图像 y，以及色散后的宽幅
    """
    C, H, W = hsi.shape
    
    # 物理现象 1：掩膜调制 (Masking)
    # 光线穿过掩膜，被 0 的地方挡住，被 1 的地方透过去
    masked_hsi = hsi * mask.unsqueeze(0) 
    
    # 计算探测器接收平面的最终宽度
    # 因为棱镜会把不同波段向右平移，所以探测器必须比原图宽一点点才能接住所有的光
    W_disp = W + step * (C - 1)
    
    # 物理现象 2 & 3：色散平移 (Dispersion) 与 探测器积分塌陷 (Integration)
    # 准备一块全黑的 2D 传感器画板
    measurement_y = torch.zeros((H, W_disp), dtype=torch.float32, device=hsi.device)
    
    for i in range(C):
        # 核心物理动作：第 i 个波段向右平移 i * step 个像素，并叠加到传感器上
        measurement_y[:, i * step : i * step + W] += masked_hsi[i, :, :]
        
    return measurement_y

def main():
    print("🚀 正在启动 CASSI 光学正向仿真引擎...")
    
    # 1. 模拟输入配置 (对齐你的 CAVE 数据)
    C, H, W = 28, 256, 256
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 为了直观看到色散效果，我们不随机生成图像，而是画一个简单的几何图形(一个发光的十字架)
    mock_hsi = torch.zeros((C, H, W), device=device)
    mock_hsi[:, 100:156, 120:136] = 1.0  # 竖条
    mock_hsi[:, 120:136, 100:156] = 1.0  # 横条
    
    # 给不同波段加上不同的强度，模拟真实光谱的起伏
    for i in range(C):
        mock_hsi[i] *= (i + 1) / C 

    # 2. 生成物理掩膜
    print("🎭 正在加载二值化物理编码掩膜 (Mask)...")
    mask = generate_random_mask(H, W, device)

    # 3. 极其暴力的物理压缩
    print("💥 光线穿过棱镜，正在发生跨维压缩塌陷...")
    measurement_y = cassi_forward_model(mock_hsi, mask, step=2) # step=2 让色散更明显一点
    
    # 4. 可视化输出
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.title("Original HSI (Band 14)")
    plt.imshow(mock_hsi[14].cpu().numpy(), cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Coded Aperture Mask (Zoom in)")
    # 只显示一小块掩膜，不然全是雪花点看不清
    plt.imshow(mask[100:150, 100:150].cpu().numpy(), cmap='gray') 
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title("CASSI 2D Measurement (y)")
    plt.imshow(measurement_y.cpu().numpy(), cmap='viridis') # 用伪彩显示累加的能量
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('cassi_simulation_demo.png', dpi=300)
    print("📸 仿真完成！快去查看 'cassi_simulation_demo.png'，看看 3D 变 2D 有多惨烈！")

if __name__ == "__main__":
    main()