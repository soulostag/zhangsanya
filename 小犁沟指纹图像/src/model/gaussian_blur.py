# src/model/gaussian_blur.py
"""
高斯模糊算法
"""

import cv2
import numpy as np


def apply(image: np.ndarray, kernel_size: int = 5, sigma_x: float = 1.0) -> np.ndarray:
    """
    对灰度图像应用高斯模糊
    :param image: 输入灰度图像 (numpy ndarray)
    :param kernel_size: 卷积核大小，必须是正奇数，默认5
    :param sigma_x: X方向标准差，默认1.0，值越大模糊程度越强
    :return: 处理后的图像
    """
    # 确保核大小为正奇数
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size < 1:
        kernel_size = 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma_x)