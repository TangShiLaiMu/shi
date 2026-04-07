import cv2
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.linalg import eigh

def edge_to_graph(edges):
    """
    将边缘图像转换为图结构：每个边缘点为节点，相邻点之间为边
    """
    points = np.argwhere(edges > 0)
    index_map = {tuple(p): i for i, p in enumerate(points)}
    G = nx.Graph()

    for i, p in enumerate(points):
        G.add_node(i, pos=(p[1], p[0]))  # pos: (x, y)
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                neighbor = (p[0] + dy, p[1] + dx)
                if tuple(neighbor) in index_map:
                    j = index_map[tuple(neighbor)]
                    G.add_edge(i, j)

    return G, points

def compute_gft(graph, signal):
    """
    图傅里叶变换（Graph Fourier Transform）
    """
    A = nx.to_numpy_array(graph)
    D = np.diag(np.sum(A, axis=1))
    L = D - A  # Unnormalized Laplacian

    eigvals, U = eigh(L)
    gft_coeffs = U.T @ signal
    return eigvals, gft_coeffs

def main():
    # 1. 加载图像 & 边缘检测
    image = cv2.imread('example.jpg', cv2.IMREAD_GRAYSCALE)
    edges = cv2.Canny(image, 100, 200)

    # 2. 构建图
    G, points = edge_to_graph(edges)

    # 3. 构建图信号（简单用边缘强度作为信号）
    signal = edges[points[:, 0], points[:, 1]].astype(float)
    signal = signal / 255.0  # 归一化

    # 4. 进行图傅里叶变换
    eigvals, gft_coeffs = compute_gft(G, signal)

    # 5. 可视化
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(image, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title("Canny Edges")
    plt.imshow(edges, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title("Graph Fourier Spectrum")
    plt.stem(eigvals, np.abs(gft_coeffs), basefmt=" ", linefmt='cyan', markerfmt='co')
    plt.xlabel("Graph Frequency")
    plt.ylabel("Amplitude")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
