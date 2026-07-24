# src/controller/file_io.py
"""
文件读写模块
处理图像文件的加载与保存（支持中文路径）
"""

import os
import cv2
import numpy as np


def load_image(filepath: str):
    """
    加载图像文件（支持中文路径）
    :param filepath: 图像文件路径
    :return: (success: bool, image: np.ndarray or None)
    """
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return False, None
    if image is None:
        return False, None
    return True, image


def save_image(filepath: str, image: np.ndarray) -> bool:
    """
    保存图像文件（支持中文路径）
    :param filepath: 保存路径
    :param image: 图像数据
    :return: 是否保存成功
    """
    ext = os.path.splitext(filepath)[1].lower()
    # 根据扩展名选择编码参数
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    try:
        success, encoded = cv2.imencode(ext, image, params)
        if success:
            encoded.tofile(filepath)
            return True
        return False
    except Exception:
        return False