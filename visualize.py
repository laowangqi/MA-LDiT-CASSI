import os
import torch
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from model import SpectralAutoencoder

def load_and_preprocess_mat(file_path):
    """
    Load a single .mat HSI cube and normalize it identically to the training phase.
    """
    mat_dict = sio.loadmat(file_path)
    data_key = [k for k in mat_dict.keys() if not k.startswith('__')][0]
    hsi_data = mat_dict[data_key].astype(np.float32)
    
    # Global Max Normalization to [0, 1]
    data_max = np.max(hsi_data)
    if data_max > 0:
        hsi_data = hsi_data / data_max
        
    return hsi_data

def get_pseudo_rgb(hsi_cube):
    """
    Extract 3 bands from the 28 bands (450nm-650nm) to synthesize a pseudo-RGB image.
    Red:   ~650nm -> index 27
    Green: ~550nm -> index 13
    Blue:  ~450nm -> index 0
    """
    r = hsi_cube[:, :, 27]
    g = hsi_cube[:, :, 13]
    b = hsi_cube[:, :, 0]
    rgb = np.stack([r, g, b], axis=-1)
    
    # Slight contrast enhancement for visualization
    rgb = np.clip(rgb * 1.5, 0, 1)
    return rgb

def main():
    # ==========================================
    # 1. Configuration & Hyperparameters
    # ==========================================
    TEST_FILE = './CAVE_512_28/scene02.mat' 
    #TEST_FILE = '/home/csusai2/桌面/MST/MST-main/datasets/TSA_real_data/Measurements/scene2.mat' 
    
    WEIGHT_PATH = './checkpoints/spectral_autoencoder_ep1200.pth'
    LATENT_DIM = 8

    print(f"👀 Loading test image: {TEST_FILE}")
    original_hsi = load_and_preprocess_mat(TEST_FILE) # Shape: [512, 512, 28]
    
    # ==========================================
    # 2. Model Preparation & Weight Loading
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpectralAutoencoder(in_bands=28, latent_dim=LATENT_DIM).to(device)
    
    # Load weights (compatible with Single GPU loading after DataParallel training)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
    model.eval() 
    print(f"🧠 Model weights loaded successfully from: {WEIGHT_PATH}")

    # ==========================================
    # 3. Full-Image Lossless Compression & Reconstruction
    # ==========================================
    # Shape transform: [H, W, C] -> [1, C, H, W]
    input_tensor = torch.from_numpy(original_hsi).permute(2, 0, 1).unsqueeze(0).to(device)
    
    print("⚡ Compressing 28D to 4D Latent Space and reconstructing back to 28D...")
    with torch.no_grad(): 
        reconstructed_tensor, latent_map = model(input_tensor)
    
    # Convert back to NumPy [H, W, C]
    reconstructed_hsi = reconstructed_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    # ==========================================
    # 4. Extract Pseudo-RGB
    # ==========================================
    rgb_original = get_pseudo_rgb(original_hsi)
    rgb_recon = get_pseudo_rgb(reconstructed_hsi)

    # ==========================================
    # 5. Extract Spectral Curve of a Random Pixel
    # ==========================================
    H, W = original_hsi.shape[0], original_hsi.shape[1]
    px, py = H // 2 + 20, W // 2 - 30 
    
    curve_original = original_hsi[px, py, :]
    curve_recon = reconstructed_hsi[px, py, :]
    
    # ==========================================
    # 6. Plotting (Academic Paper Style)
    # ==========================================
    print("🎨 Generating comparison plots...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Hyperspectral 4D Latent Reconstruction Validation (28 -> 4 -> 28 Bands)', fontsize=16)

    # Plot 1: Original RGB
    axes[0].imshow(rgb_original)
    axes[0].set_title('Original HSI (Pseudo RGB)')
    axes[0].axis('off')
    axes[0].plot(py, px, 'r*', markersize=10, label='Sampled Pixel')
    axes[0].legend()

    # Plot 2: Reconstructed RGB
    axes[1].imshow(rgb_recon)
    axes[1].set_title('Reconstructed HSI (from 4D Latent)')
    axes[1].axis('off')

    # Plot 3: Spectral Signature Comparison
    x_bands = np.linspace(450, 650, 28) 
    axes[2].plot(x_bands, curve_original, 'b-o', label='Ground Truth', linewidth=2)
    axes[2].plot(x_bands, curve_recon, 'r--x', label='Reconstructed', linewidth=2)
    axes[2].set_title(f'Spectral Signature at Pixel ({px}, {py})')
    axes[2].set_xlabel('Wavelength (nm)')
    axes[2].set_ylabel('Normalized Reflectance')
    axes[2].grid(True, linestyle='--', alpha=0.6)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('reconstruction_result.png', dpi=300)
    print("🎆 Plotting complete! Saved as 'reconstruction_result.png'.")
    
    # 如果是在纯命令行服务器上运行，可以把 plt.show() 注释掉，直接去文件夹里看图
    # plt.show()

if __name__ == "__main__":
    main()