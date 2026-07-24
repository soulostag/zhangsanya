# src/model/sharpen.py
"""
图像锐化算法（Unsharp Mask）
"""

import cv2
import numpy as np


def apply(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    对灰度图像应用锐化（Unsharp Mask）
    :param image: 输入灰度图像 (numpy ndarray)
    :param strength: 锐化强度，默认1.0，范围 [0, 5]
    :return: 处理后的图像
    """
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)