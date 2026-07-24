# src/model/clahe.py
"""
CLAHE (对比度受限的自适应直方图均衡化) 算法
"""

import cv2
import numpy as np


def apply(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """
    对灰度图像应用 CLAHE 处理
    :param image: 输入灰度图像 (numpy ndarray)
    :param clip_limit: 对比度限制阈值，默认2.0，范围 [0, ∞)，值越大对比度越强
    :param tile_grid_size: 分块大小，默认8，即将图像分为 tile_grid_size x tile_grid_size 个块
    :return: 处理后的图像
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    return clahe.apply(image)