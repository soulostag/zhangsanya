# src/controller/__init__.py
"""
MVC - Controller 层
负责协调 Model 与 View，处理用户交互逻辑
"""

import os
import cv2
import numpy as np
from .file_io import load_image, save_image as file_save
from ..model.clahe import apply as clahe_apply
from ..model.gaussian_blur import apply as gaussian_blur_apply


class Controller:
    """图像处理控制器"""

    def __init__(self, model, view):
        self.model = model
        self.view = view

    def run(self):
        self.view.init_ui(self)
        self.view.start_mainloop()

    # ---- 图像操作 ----

    def load_image(self, filepath: str):
        if not filepath:
            self.view.show_error("未选择文件")
            return
        if not os.path.isfile(filepath):
            self.view.show_error(f"文件不存在: {filepath}")
            return
        success = self.model.load_image(filepath)
        if success:
            info = self.model.get_image_info()
            self.view.update_status(f"已加载: {os.path.basename(filepath)} ({info['width']}x{info['height']})")
            self.view.show_original(self.model.get_original_image())
            self.view.show_processed(self.model.get_processed_image())
        else:
            self.view.show_error("图像加载失败，请检查文件格式")

    def apply_clahe(self, clip_limit: float, tile_grid_size: int):
        if self._check_image_loaded():
            self.model.clahe(clip_limit=clip_limit, tile_grid_size=tile_grid_size)
            self.view.show_processed(self.model.get_processed_image())
            self._update_history_status()

    def apply_gaussian_blur(self, kernel_size: int, sigma_x: float):
        if self._check_image_loaded():
            self.model.gaussian_blur(kernel_size=kernel_size, sigma_x=sigma_x)
            self.view.show_processed(self.model.get_processed_image())
            self._update_history_status()

    def apply_sharpen(self, strength: float):
        if self._check_image_loaded():
            self.model.sharpen(strength=strength)
            self.view.show_processed(self.model.get_processed_image())
            self._update_history_status()

    def reset_image(self):
        self.model.reset_to_original()
        self.view.show_processed(self.model.get_processed_image())
        self.view.update_status("已重置为原始图像")
        self.view.clear_history()

    def undo(self):
        if self.model.can_undo():
            self.model.undo()
            self.view.show_processed(self.model.get_processed_image())
            history = self.model.get_history()
            self.view.append_history(history)
            if history:
                self.view.update_status(f"已撤回: {history[-1][0]} ({history[-1][1]})")
            else:
                self.view.update_status("已撤回至原始图像")
        else:
            self.view.show_error("没有可撤回的步骤")

    def save_image(self, filepath: str):
        if self._check_image_loaded():
            if filepath:
                image = self.model.get_processed_image()
                if file_save(filepath, image):
                    self.view.update_status(f"已保存: {filepath}")
                else:
                    self.view.show_error("保存失败，请检查路径和格式")
            else:
                self.view.show_error("未指定保存路径")

    # ---- 内部辅助 ----

    def _check_image_loaded(self) -> bool:
        if self.model.get_processed_image() is None:
            self.view.show_error("请先加载图像")
            return False
        return True

    def _update_history_status(self):
        history = self.model.get_history()
        self.view.update_status(f"最近操作: {history[-1][0]} ({history[-1][1]})")
        self.view.append_history(history)