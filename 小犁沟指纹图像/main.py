# main.py
"""
MVC 小工具入口文件
"""

import sys
from src.controller import Controller
from src.model import Model
from src.view import View


def main():
    """程序主入口"""
    model = Model()
    view = View()
    controller = Controller(model, view)
    controller.run()


if __name__ == "__main__":
    main()
