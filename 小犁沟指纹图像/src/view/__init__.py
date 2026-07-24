# src/view/__init__.py
"""
MVC - View 层
负责 GUI 界面展示与用户交互（基于 PyQt5）
"""

import sys
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGroupBox, QSlider, QFileDialog,
    QMessageBox, QSplitter, QTextEdit, QCheckBox,
    QScrollArea, QAction, QGridLayout,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from .image_preview import ImagePreviewWidget


class View:
    """GUI 视图类"""

    def __init__(self):
        self.root = None
        self.controller = None
        self.original_view = None
        self.processed_view = None
        self.clahe_clip_slider = None
        self.clahe_tile_slider = None
        self.clahe_clip_value_label = None
        self.clahe_tile_value_label = None
        self.gauss_kernel_slider = None
        self.gauss_sigma_slider = None
        self.gauss_kernel_value_label = None
        self.gauss_sigma_value_label = None
        self.sharpen_strength_slider = None
        self.sharpen_strength_value_label = None
        self.status_bar = None
        self.history_text = None
        self.sync_checkbox = None

    def init_ui(self, controller):
        self.controller = controller
        self.app = QApplication(sys.argv)
        self.root = QMainWindow()
        self.root.setWindowTitle("小犁沟：指纹图像处理（by杭州景区公安张三亚）")
        self.root.resize(1200, 750)
        self.root.setMinimumSize(900, 600)
        self._build_menu()
        self._build_main_layout()
        self._build_status_bar()

    # ---- 菜单栏 ----

    def _build_menu(self):
        menubar = self.root.menuBar()
        file_menu = menubar.addMenu("文件")
        open_action = QAction("打开图像 (Ctrl+O)", self.root)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._on_open_file)
        file_menu.addAction(open_action)
        save_action = QAction("保存结果 (Ctrl+S)", self.root)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._on_save_file)
        file_menu.addAction(save_action)
        file_menu.addSeparator()
        exit_action = QAction("退出", self.root)
        exit_action.triggered.connect(self.root.close)
        file_menu.addAction(exit_action)

        edit_menu = menubar.addMenu("编辑")
        undo_action = QAction("撤回上一步 (Ctrl+Z)", self.root)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.triggered.connect(self._on_undo)
        edit_menu.addAction(undo_action)

        help_menu = menubar.addMenu("帮助")
        about_action = QAction("关于", self.root)
        about_action.triggered.connect(
            lambda: QMessageBox.about(self.root, "关于", "小犁沟：指纹图像处理\nby 杭州景区公安张三亚")
        )
        help_menu.addAction(about_action)

    # ---- 主布局 ----

    def _build_main_layout(self):
        central_widget = QWidget()
        self.root.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(5)

        # 左侧：控制面板
        control_widget = QWidget()
        control_widget.setMinimumWidth(320)
        control_layout = QVBoxLayout(control_widget)
        control_layout.setSpacing(8)
        control_layout.setContentsMargins(8, 8, 8, 8)

        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setWidget(control_widget)
        control_scroll.setMinimumWidth(340)
        control_scroll.setMaximumWidth(420)

        # 文件操作
        btn_group = QGroupBox("文件操作")
        btn_layout = QHBoxLayout(btn_group)
        open_btn = QPushButton("打开")
        open_btn.clicked.connect(self._on_open_file)
        save_btn = QPushButton("保存")
        save_btn.clicked.connect(self._on_save_file)
        btn_layout.addWidget(open_btn)
        btn_layout.addWidget(save_btn)
        control_layout.addWidget(btn_group)

        # CLAHE
        clahe_group = QGroupBox("CLAHE")
        clahe_layout = QGridLayout(clahe_group)
        clahe_layout.addWidget(QLabel("clip_limit:"), 0, 0)
        self.clahe_clip_slider = QSlider(Qt.Horizontal)
        self.clahe_clip_slider.setRange(5, 100)
        self.clahe_clip_slider.setValue(20)
        self.clahe_clip_slider.valueChanged.connect(self._on_clahe_slider_change)
        clahe_layout.addWidget(self.clahe_clip_slider, 1, 0)
        self.clahe_clip_value_label = QLabel("2.0")
        self.clahe_clip_value_label.setFixedWidth(40)
        clahe_layout.addWidget(self.clahe_clip_value_label, 1, 1)
        clahe_layout.addWidget(QLabel("tile_size:"), 2, 0)
        self.clahe_tile_slider = QSlider(Qt.Horizontal)
        self.clahe_tile_slider.setRange(1, 32)
        self.clahe_tile_slider.setValue(8)
        self.clahe_tile_slider.valueChanged.connect(self._on_clahe_slider_change)
        clahe_layout.addWidget(self.clahe_tile_slider, 3, 0)
        self.clahe_tile_value_label = QLabel("8")
        self.clahe_tile_value_label.setFixedWidth(40)
        clahe_layout.addWidget(self.clahe_tile_value_label, 3, 1)
        apply_clahe_btn = QPushButton("应用 CLAHE")
        apply_clahe_btn.clicked.connect(self._on_apply_clahe)
        clahe_layout.addWidget(apply_clahe_btn, 4, 0, 1, 2)
        control_layout.addWidget(clahe_group)

        # 高斯模糊
        gauss_group = QGroupBox("高斯模糊")
        gauss_layout = QGridLayout(gauss_group)
        gauss_layout.addWidget(QLabel("kernel_size:"), 0, 0)
        self.gauss_kernel_slider = QSlider(Qt.Horizontal)
        self.gauss_kernel_slider.setRange(1, 31)
        self.gauss_kernel_slider.setValue(5)
        self.gauss_kernel_slider.setSingleStep(2)
        self.gauss_kernel_slider.valueChanged.connect(self._on_gauss_slider_change)
        gauss_layout.addWidget(self.gauss_kernel_slider, 1, 0)
        self.gauss_kernel_value_label = QLabel("5")
        self.gauss_kernel_value_label.setFixedWidth(40)
        gauss_layout.addWidget(self.gauss_kernel_value_label, 1, 1)
        gauss_layout.addWidget(QLabel("sigma_x:"), 2, 0)
        self.gauss_sigma_slider = QSlider(Qt.Horizontal)
        self.gauss_sigma_slider.setRange(1, 200)
        self.gauss_sigma_slider.setValue(10)
        self.gauss_sigma_slider.valueChanged.connect(self._on_gauss_slider_change)
        gauss_layout.addWidget(self.gauss_sigma_slider, 3, 0)
        self.gauss_sigma_value_label = QLabel("1.0")
        self.gauss_sigma_value_label.setFixedWidth(40)
        gauss_layout.addWidget(self.gauss_sigma_value_label, 3, 1)
        apply_gauss_btn = QPushButton("应用高斯模糊")
        apply_gauss_btn.clicked.connect(self._on_apply_gaussian)
        gauss_layout.addWidget(apply_gauss_btn, 4, 0, 1, 2)
        control_layout.addWidget(gauss_group)

        # 锐化
        sharpen_group = QGroupBox("锐化")
        sharpen_layout = QGridLayout(sharpen_group)
        sharpen_layout.addWidget(QLabel("strength:"), 0, 0)
        self.sharpen_strength_slider = QSlider(Qt.Horizontal)
        self.sharpen_strength_slider.setRange(0, 50)
        self.sharpen_strength_slider.setValue(10)
        self.sharpen_strength_slider.valueChanged.connect(self._on_sharpen_slider_change)
        sharpen_layout.addWidget(self.sharpen_strength_slider, 1, 0)
        self.sharpen_strength_value_label = QLabel("1.0")
        self.sharpen_strength_value_label.setFixedWidth(40)
        sharpen_layout.addWidget(self.sharpen_strength_value_label, 1, 1)
        apply_sharpen_btn = QPushButton("应用锐化")
        apply_sharpen_btn.clicked.connect(self._on_apply_sharpen)
        sharpen_layout.addWidget(apply_sharpen_btn, 2, 0, 1, 2)
        control_layout.addWidget(sharpen_group)

        # 撤回/重置
        undo_reset_frame = QWidget()
        undo_reset_layout = QHBoxLayout(undo_reset_frame)
        undo_reset_layout.setContentsMargins(0, 0, 0, 0)
        undo_btn = QPushButton("撤回")
        undo_btn.clicked.connect(self._on_undo)
        reset_btn = QPushButton("重置")
        reset_btn.clicked.connect(self._on_reset)
        undo_reset_layout.addWidget(undo_btn)
        undo_reset_layout.addWidget(reset_btn)
        control_layout.addWidget(undo_reset_frame)

        # 处理历史
        history_group = QGroupBox("处理历史")
        history_layout = QVBoxLayout(history_group)
        self.history_text = QTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setFont(QFont("Consolas", 9))
        history_layout.addWidget(self.history_text)
        control_layout.addWidget(history_group)

        control_layout.addStretch()
        main_layout.addWidget(control_scroll)

        # 右侧：图像显示区
        image_frame = QWidget()
        image_layout = QVBoxLayout(image_frame)
        image_layout.setSpacing(3)
        image_layout.setContentsMargins(0, 0, 0, 0)

        compare_splitter = QSplitter(Qt.Horizontal)

        original_group = QGroupBox("原始图像")
        original_layout = QVBoxLayout(original_group)
        original_layout.setSpacing(2)
        original_layout.setContentsMargins(3, 3, 3, 3)
        self.original_view = ImagePreviewWidget()
        original_layout.addWidget(self.original_view)
        compare_splitter.addWidget(original_group)

        processed_group = QGroupBox("处理结果")
        processed_layout = QVBoxLayout(processed_group)
        processed_layout.setSpacing(2)
        processed_layout.setContentsMargins(3, 3, 3, 3)
        self.processed_view = ImagePreviewWidget()
        processed_layout.addWidget(self.processed_view)
        compare_splitter.addWidget(processed_group)

        compare_splitter.setSizes([600, 600])
        image_layout.addWidget(compare_splitter, stretch=1)

        # 工具栏
        toolbar = QHBoxLayout()
        self.reset_zoom_btn = QPushButton("复位")
        self.reset_zoom_btn.clicked.connect(self._on_reset_zoom)
        toolbar.addWidget(self.reset_zoom_btn)
        self.sync_checkbox = QCheckBox("同步")
        self.sync_checkbox.setChecked(True)
        self.sync_checkbox.stateChanged.connect(self._on_sync_changed)
        toolbar.addWidget(self.sync_checkbox)
        toolbar.addStretch()
        image_layout.addLayout(toolbar)

        main_layout.addWidget(image_frame, stretch=1)

        # 默认同步
        self.original_view.setSyncPartner(self.processed_view)
        self.processed_view.setSyncPartner(self.original_view)

    def _build_status_bar(self):
        self.status_bar = self.root.statusBar()
        self.status_bar.showMessage("就绪 - 请打开图像开始处理")

    # ---- 图像显示 ----

    def show_original(self, image):
        self.original_view.setImage(image)

    def show_processed(self, image):
        self.processed_view.setImage(image)

    # ---- 回调方法 ----

    def _on_open_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self.root, "选择图像文件", "",
            "所有支持的图像 (*.bmp *.jpg *.jpeg *.png *.tif *.tiff);;"
            "BMP (*.bmp);;JPEG (*.jpg *.jpeg);;PNG (*.png);;"
            "TIFF (*.tif *.tiff);;所有文件 (*.*)",
        )
        if filepath:
            self.controller.load_image(filepath)

    def _on_save_file(self):
        filepath, _ = QFileDialog.getSaveFileName(
            self.root, "保存处理结果", "",
            "BMP (*.bmp);;JPEG (*.jpg *.jpeg);;PNG (*.png);;TIFF (*.tif *.tiff)",
        )
        if filepath:
            self.controller.save_image(filepath)

    def _on_apply_clahe(self):
        self.controller.apply_clahe(self.clahe_clip_slider.value() / 10.0, self.clahe_tile_slider.value())

    def _on_apply_gaussian(self):
        self.controller.apply_gaussian_blur(self.gauss_kernel_slider.value(), self.gauss_sigma_slider.value() / 10.0)

    def _on_apply_sharpen(self):
        self.controller.apply_sharpen(self.sharpen_strength_slider.value() / 10.0)

    def _on_reset(self):
        self.controller.reset_image()

    def _on_undo(self):
        self.controller.undo()

    def _on_reset_zoom(self):
        self.original_view.resetZoom()
        self.processed_view.resetZoom()

    def _on_sync_changed(self, state):
        if state == Qt.Checked:
            self.original_view.setSyncPartner(self.processed_view)
            self.processed_view.setSyncPartner(self.original_view)
        else:
            self.original_view.setSyncPartner(None)
            self.processed_view.setSyncPartner(None)

    def _on_clahe_slider_change(self):
        self.clahe_clip_value_label.setText(f"{self.clahe_clip_slider.value() / 10.0:.1f}")
        self.clahe_tile_value_label.setText(str(self.clahe_tile_slider.value()))

    def _on_gauss_slider_change(self):
        self.gauss_kernel_value_label.setText(str(self.gauss_kernel_slider.value()))
        self.gauss_sigma_value_label.setText(f"{self.gauss_sigma_slider.value() / 10.0:.1f}")

    def _on_sharpen_slider_change(self):
        self.sharpen_strength_value_label.setText(f"{self.sharpen_strength_slider.value() / 10.0:.1f}")

    # ---- 状态与反馈 ----

    def update_status(self, message: str):
        self.status_bar.showMessage(message)

    def show_error(self, message: str):
        QMessageBox.critical(self.root, "错误", message)

    def append_history(self, history):
        self.history_text.clear()
        for i, (name, params) in enumerate(history):
            self.history_text.append(f"{i+1}. {name}: {params}")

    def clear_history(self):
        self.history_text.clear()

    def start_mainloop(self):
        self.root.show()
        sys.exit(self.app.exec_())