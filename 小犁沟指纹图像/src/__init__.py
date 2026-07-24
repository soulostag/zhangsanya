# src/__init__.py
"""
MVC 小工具包初始化文件
"""

from .model import Model
from .view import View
from .controller import Controller

__all__ = ["Model", "View", "Controller"]
