# src/model/__init__.py
"""
MVC - Model 层
负责图像数据管理，协调各算法模块与撤回管理器
"""

import cv2
import numpy as np
from .clahe import apply as clahe_apply
from .gaussian_blur import apply as gaussian_blur_apply
from .sharpen import apply as sharpen_apply
from .undo_manager import UndoManager


class Model:
    """图像处理模型类（数据管理层）"""

    def __init__(self):
        self._original_image = None
        self._processed_image = None
        self._image_path = None
        self._undo_manager = UndoManager()

    # ---- 图像读写 ----

    def load_image(self, filepath: str) -> bool:
        """
        加载图像文件（支持中文路径）
        :param filepath: 图像文件路径
        :return: 是否加载成功
        """
        try:
            data = np.fromfile(filepath, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        except Exception:
            return False
        if image is None:
            return False
        self._original_image = image.copy()
        self._processed_image = image.copy()
        self._image_path = filepath
        self._undo_manager.clear()
        return True

    def get_original_image(self):
        return self._original_image

    def get_processed_image(self):
        return self._processed_image

    def get_image_info(self) -> dict:
        if self._processed_image is None:
            return {}
        h, w = self._processed_image.shape
        return {"width": w, "height": h, "path": self._image_path, "dtype": str(self._processed_image.dtype)}

    # ---- 算法调用（通过 undo_manager 管理撤回） ----

    def clahe(self, clip_limit: float = 2.0, tile_grid_size: int = 8):
        if self._processed_image is None:
            return None
        self._undo_manager.push(self._processed_image.copy(), "CLAHE", {"clip_limit": clip_limit, "tile_grid_size": tile_grid_size})
        self._processed_image = clahe_apply(self._processed_image, clip_limit, tile_grid_size)
        return self._processed_image

    def gaussian_blur(self, kernel_size: int = 5, sigma_x: float = 1.0):
        if self._processed_image is None:
            return None
        self._undo_manager.push(self._processed_image.copy(), "GaussianBlur", {"kernel_size": kernel_size, "sigma_x": sigma_x})
        self._processed_image = gaussian_blur_apply(self._processed_image, kernel_size, sigma_x)
        return self._processed_image

    def sharpen(self, strength: float = 1.0):
        if self._processed_image is None:
            return None
        self._undo_manager.push(self._processed_image.copy(), "Sharpen", {"strength": strength})
        self._processed_image = sharpen_apply(self._processed_image, strength)
        return self._processed_image

    # ---- 撤回与重置 ----

    def undo(self) -> bool:
        snapshot = self._undo_manager.pop()
        if snapshot is None:
            return False
        self._processed_image = snapshot.copy()
        return True

    def can_undo(self) -> bool:
        return self._undo_manager.can_undo()

    def get_history(self):
        return self._undo_manager.get_history()

    def reset_to_original(self):
        if self._original_image is not None:
            self._processed_image = self._original_image.copy()
            self._undo_manager.clear()