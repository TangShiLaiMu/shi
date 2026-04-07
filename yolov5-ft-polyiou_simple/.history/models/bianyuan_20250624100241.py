import cv2
import numpy as np
import matplotlib.pyplot as plt

def fourier_power_spectrum(contour, n_descriptors=32):
    # 将轮廓变为复数序列
    contour = contour.squeeze()
    complex_contour = contour[:, 0] + 1j * contour[:, 1]

    # 进行傅里叶变换
    fft_result = np.fft.fft(complex_contour)
    
    # 截断高频，仅保留前 n 个频率分量（对称）
    fft_result = fft_result[:n_descriptors]

    # 取实部与虚部（类似 ai, bi, ci, di）
    ai = fft_result.real
    bi = fft_result.imag

    # 计算功率谱：pi = ai^2 + bi^2
    power_spectrum = ai**2 + bi**2

    return power_spectrum

def main():
    # 1. 加载图像（灰度）
    image = cv2.imread('example.jpg', cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("图片加载失败。请确保路径正确。")
        return

    # 2. 边缘检测（Canny）
    edges = cv2.Canny(image, 100, 200)

    # 3. 轮廓提取
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        print("未检测到轮廓。")
        return

    # 4. 选取最大的轮廓
    contour = max(contours, key=cv2.contourArea)

    # 5. 计算傅里叶功率谱
    spectrum = fourier_power_spectrum(contour, n_descriptors=32)

    # 6. 可视化
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.title("Detected Edges")
    plt.imshow(edges, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Fourier Power Spectrum of Contour")
    plt.bar(range(len(spectrum)), spectrum, color='cyan')
    plt.xlabel("Frequency Order")
    plt.ylabel("Power")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
