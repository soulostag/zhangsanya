# -*- coding: utf-8 -*-
"""
图片分析工具 (PyQt5 GUI)
- 功能一:直方图分析 — 灰度/RGB 通道直方图,科研论文风格输出
- 功能二:对比度改善因子 (CIF) — 计算处理后图像对比度提升倍数
- 功能三:结构相似性指数 (SSIM) — 评估图像结构相似度 + 热力图
- 科研插图: 原图 | PS图 | CLAHE图 并排,底部标注指标值
- 科研论文风格: 黑白灰配色、衬线字体、300dpi
"""

import os
import sys
import io
import csv as csv_mod
import numpy as np
from PIL import Image

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QSpinBox, QDoubleSpinBox, QLineEdit, QPushButton,
    QCheckBox, QComboBox, QFileDialog, QGroupBox, QFormLayout,
    QScrollArea, QMessageBox, QSizePolicy,
    QListWidget, QAbstractItemView, QRadioButton,
    QButtonGroup, QTextEdit,
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QPixmap, QImage

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════════════════
#  科研论文全局样式
# ═══════════════════════════════════════════════════════════════════
def set_academic_style(fontsize=8):
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'SimSun', 'FangSong'],
        'mathtext.fontset': 'stix',
        'font.size': fontsize,
        'axes.linewidth': 0.8,
        'axes.edgecolor': 'black',
        'axes.labelsize': fontsize,
        'axes.titlesize': fontsize,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3,
        'ytick.minor.size': 1.5,
        'xtick.labelsize': fontsize,
        'ytick.labelsize': fontsize,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'legend.frameon': False,
        'legend.fontsize': fontsize,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
    })


# ═══════════════════════════════════════════════════════════════════
#  SSIM 计算核心
# ═══════════════════════════════════════════════════════════════════
def compute_ssim(img1, img2, win_size=None, data_range=255, gaussian_weights=True, sigma=1.5):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    if img1.shape != img2.shape:
        raise ValueError(f"图像尺寸不匹配: {img1.shape} vs {img2.shape}")
    h, w = img1.shape
    if win_size is None:
        win_size = 7
    win_size = min(win_size, h, w)
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        win_size = 3
    try:
        from skimage.metrics import structural_similarity as ski_ssim
        ssim_val, ssim_map = ski_ssim(img1, img2, win_size=win_size,
                                       data_range=data_range,
                                       gaussian_weights=gaussian_weights,
                                       full=True, sigma=sigma)
        return float(ssim_val), ssim_map
    except ImportError:
        pass
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    from scipy.ndimage import uniform_filter
    mu1 = uniform_filter(img1, size=win_size)
    mu2 = uniform_filter(img2, size=win_size)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = np.clip(uniform_filter(img1 * img1, size=win_size) - mu1_sq, 0, None)
    sigma2_sq = np.clip(uniform_filter(img2 * img2, size=win_size) - mu2_sq, 0, None)
    sigma12 = uniform_filter(img1 * img2, size=win_size) - mu1_mu2
    ssim_map = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(np.mean(ssim_map)), ssim_map


# ═══════════════════════════════════════════════════════════════════
#  Matplotlib 画布
# ═══════════════════════════════════════════════════════════════════
class HistogramCanvas(FigureCanvas):
    def __init__(self, parent=None, width=6, height=4.5, dpi=150):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor='white')
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


# ═══════════════════════════════════════════════════════════════════
#  自定义工具栏: 重写保存方法,用 BytesIO 解决中文路径问题
# ═══════════════════════════════════════════════════════════════════
class CustomToolbar(NavigationToolbar):
    def save_figure(self, *args):
        """重写保存方法,用 BytesIO 二进制写入避免中文路径问题"""
        fmt = self.canvas.fig.canvas.get_default_filetype()
        default_name = f"figure.{fmt}"
        path, _ = QFileDialog.getSaveFileName(
            self, "保存图片", default_name,
            f"{fmt.upper()} 文件 (*.{fmt});;所有文件 (*)"
        )
        if not path:
            return
        try:
            buf = io.BytesIO()
            self.canvas.fig.savefig(
                buf, format=fmt, dpi=self.canvas.fig.dpi,
                bbox_inches='tight', facecolor='white',
                edgecolor='none', pad_inches=0.05
            )
            data = buf.getvalue()
            buf.close()
            if not data:
                raise RuntimeError("渲染输出为空")
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(path, 'wb') as f:
                f.write(data)
            size = os.path.getsize(path)
            if size == 0:
                raise RuntimeError("写入后文件为空")
            QMessageBox.information(self, "保存成功", f"文件已保存至:\n{path}\n大小: {size:,} 字节")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"{type(e).__name__}: {e}")


# ═══════════════════════════════════════════════════════════════════
#  主窗口
# ═══════════════════════════════════════════════════════════════════
class ImageAnalysisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("图片分析工具 — 直方图 & CIF & SSIM")
        self.setMinimumSize(1250, 780)

        # 直方图模式数据
        self.image_list = []

        # CIF / SSIM / 科研插图 共用: 三槽位
        self.slot_original = None   # {'path', 'image', 'name'} or None
        self.slot_ps = None
        self.slot_clahe = None

        # 计算结果缓存
        self._cif_results = None    # dict
        self._ssim_results = None   # dict

        self._init_ui()

    # ═══════════════════════════════════════════════════════════
    #  UI 初始化
    # ═══════════════════════════════════════════════════════════
    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(6)
        root.setContentsMargins(6, 6, 6, 6)

        # ── 顶部功能切换 ──
        mode_bar = QHBoxLayout()
        mode_label = QLabel("功能模式:")
        mode_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        mode_bar.addWidget(mode_label)

        self.mode_group = QButtonGroup(self)
        self.mode_hist_btn = QRadioButton("直方图分析")
        self.mode_cif_btn = QRadioButton("对比度改善因子 (CIF)")
        self.mode_ssim_btn = QRadioButton("结构相似性指数 (SSIM)")
        self.mode_hist_btn.setChecked(True)
        self.mode_group.addButton(self.mode_hist_btn, 0)
        self.mode_group.addButton(self.mode_cif_btn, 1)
        self.mode_group.addButton(self.mode_ssim_btn, 2)
        self.mode_group.buttonClicked.connect(self._on_mode_changed)
        mode_bar.addWidget(self.mode_hist_btn)
        mode_bar.addWidget(self.mode_cif_btn)
        mode_bar.addWidget(self.mode_ssim_btn)
        mode_bar.addStretch()
        root.addLayout(mode_bar)

        # ── 主体 ──
        body = QHBoxLayout()
        body.setSpacing(6)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(520)
        scroll.setMaximumWidth(580)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.left_panel = QWidget()
        self.left_layout = QVBoxLayout(self.left_panel)
        self.left_layout.setSpacing(6)
        self.left_layout.setContentsMargins(4, 4, 4, 4)

        self._build_file_group()          # 直方图专用
        self._build_hist_params_group()   # 直方图参数 + 操作
        self._build_shared_image_group()  # CIF/SSIM/科研插图 共用上传
        self._build_cif_params_group()    # CIF 算法参数
        self._build_ssim_params_group()   # SSIM 算法参数
        self._build_metric_action_group() # 计算/科研插图/保存/导出
        self._build_output_group()        # 输出格式 (共享)

        self.left_layout.addStretch()
        scroll.setWidget(self.left_panel)
        body.addWidget(scroll)

        # 右侧画布
        self.right_widget = QWidget()
        self.right_layout = QVBoxLayout(self.right_widget)
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = HistogramCanvas(self, width=6, height=4.5, dpi=150)
        self.toolbar = CustomToolbar(self.canvas, self)
        self.right_layout.addWidget(self.toolbar)
        self.right_layout.addWidget(self.canvas, stretch=1)
        body.addWidget(self.right_widget, stretch=1)
        root.addLayout(body)

        self.statusBar().showMessage("请添加图片文件")

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(200)
        self._resize_timer.timeout.connect(self._on_resized)

        self._on_mode_changed()

    # ── 直方图: 图片文件组 ──
    def _build_file_group(self):
        self.file_group = QGroupBox("图片文件")
        lay = QVBoxLayout()
        btn_row = QHBoxLayout()
        self.add_img_btn = QPushButton("添加图片")
        self.add_img_btn.clicked.connect(self._add_images)
        self.add_folder_btn = QPushButton("添加文件夹")
        self.add_folder_btn.clicked.connect(self._add_folder)
        btn_row.addWidget(self.add_img_btn)
        btn_row.addWidget(self.add_folder_btn)
        lay.addLayout(btn_row)
        self.clear_img_btn = QPushButton("清空列表")
        self.clear_img_btn.clicked.connect(self._clear_images)
        lay.addWidget(self.clear_img_btn)
        self.img_listwidget = QListWidget()
        self.img_listwidget.setFixedHeight(100)
        self.img_listwidget.setSelectionMode(QAbstractItemView.SingleSelection)
        lay.addWidget(self.img_listwidget)
        self.thumb_label = QLabel("无预览")
        self.thumb_label.setFixedHeight(120)
        self.thumb_label.setAlignment(Qt.AlignCenter)
        self.thumb_label.setStyleSheet("border: 1px solid #cccccc; background: #f5f5f5;")
        lay.addWidget(self.thumb_label)
        self.img_info_label = QLabel("")
        self.img_info_label.setWordWrap(True)
        lay.addWidget(self.img_info_label)
        self.file_group.setLayout(lay)
        self.left_layout.addWidget(self.file_group)
        self.img_listwidget.currentRowChanged.connect(self._on_image_selected)

    # ── 直方图: 参数 + 操作 ──
    def _build_hist_params_group(self):
        self.hist_param_group = QGroupBox("直方图参数")
        form = QFormLayout()
        self.channel_combo = QComboBox()
        self.channel_combo.addItems(["灰度 (Gray)", "RGB 三通道", "仅 R 通道", "仅 G 通道", "仅 B 通道"])
        form.addRow("通道:", self.channel_combo)
        self.bins_spin = QSpinBox()
        self.bins_spin.setRange(16, 512)
        self.bins_spin.setValue(256)
        self.bins_spin.setSingleStep(8)
        form.addRow("分箱数 (bins):", self.bins_spin)
        self.yaxis_combo = QComboBox()
        self.yaxis_combo.addItems(["像素数 (Count)", "概率密度 (Density)", "归一化频率 (Normed)"])
        form.addRow("Y 轴:", self.yaxis_combo)
        self.fill_check = QCheckBox("填充柱子")
        self.fill_check.setChecked(True)
        form.addRow(self.fill_check)
        self.kde_check = QCheckBox("平滑包络线")
        form.addRow(self.kde_check)
        self.cumulative_check = QCheckBox("累积分布 (CDF)")
        form.addRow(self.cumulative_check)
        self.log_check = QCheckBox("Y 轴对数刻度")
        form.addRow(self.log_check)
        self.hist_param_group.setLayout(form)
        self.left_layout.addWidget(self.hist_param_group)

        self.hist_action_group = QGroupBox("直方图操作")
        alay = QVBoxLayout()
        self.preview_btn = QPushButton("生成直方图")
        self.preview_btn.setStyleSheet("font-weight: bold; padding: 8px;")
        self.preview_btn.clicked.connect(self._update_histogram)
        alay.addWidget(self.preview_btn)
        self.save_hist_btn = QPushButton("保存直方图图片")
        self.save_hist_btn.clicked.connect(self._save_histogram)
        alay.addWidget(self.save_hist_btn)
        self.save_csv_btn = QPushButton("导出直方图数据 (CSV)")
        self.save_csv_btn.clicked.connect(self._save_csv)
        alay.addWidget(self.save_csv_btn)
        self.hist_action_group.setLayout(alay)
        self.left_layout.addWidget(self.hist_action_group)
        self.channel_combo.currentIndexChanged.connect(self._update_histogram)
        self.yaxis_combo.currentIndexChanged.connect(self._on_ymode_changed)

    # ── 共用: 三槽位图像上传 (CIF/SSIM/科研插图) ──
    def _build_shared_image_group(self):
        self.shared_img_group = QGroupBox("图像上传 (原图 / PS / CLAHE)")
        form = QFormLayout()

        # 原图
        row1 = QHBoxLayout()
        self.slot_orig_btn = QPushButton("上传原图")
        self.slot_orig_btn.clicked.connect(lambda: self._upload_slot('original'))
        self.slot_orig_label = QLabel("未选择")
        self.slot_orig_label.setWordWrap(True)
        self.slot_orig_label.setStyleSheet("color: #666;")
        row1.addWidget(self.slot_orig_btn)
        row1.addWidget(self.slot_orig_label, stretch=1)
        form.addRow("(a) 原图:", row1)

        # PS 处理图
        row2 = QHBoxLayout()
        self.slot_ps_btn = QPushButton("上传 PS 处理图")
        self.slot_ps_btn.clicked.connect(lambda: self._upload_slot('ps'))
        self.slot_ps_label = QLabel("未选择")
        self.slot_ps_label.setWordWrap(True)
        self.slot_ps_label.setStyleSheet("color: #666;")
        row2.addWidget(self.slot_ps_btn)
        row2.addWidget(self.slot_ps_label, stretch=1)
        form.addRow("(b) PS 处理图:", row2)

        # CLAHE 处理图
        row3 = QHBoxLayout()
        self.slot_clahe_btn = QPushButton("上传 CLAHE 处理图")
        self.slot_clahe_btn.clicked.connect(lambda: self._upload_slot('clahe'))
        self.slot_clahe_label = QLabel("未选择")
        self.slot_clahe_label.setWordWrap(True)
        self.slot_clahe_label.setStyleSheet("color: #666;")
        row3.addWidget(self.slot_clahe_btn)
        row3.addWidget(self.slot_clahe_label, stretch=1)
        form.addRow("(c) CLAHE 处理图:", row3)

        self.slot_clear_btn = QPushButton("清空所有图片")
        self.slot_clear_btn.clicked.connect(self._clear_slots)
        form.addRow(self.slot_clear_btn)

        self.shared_img_group.setLayout(form)
        self.left_layout.addWidget(self.shared_img_group)

    # ── CIF 算法参数 ──
    def _build_cif_params_group(self):
        self.cif_param_group = QGroupBox("CIF 参数")
        form = QFormLayout()
        self.block_size_spin = QSpinBox()
        self.block_size_spin.setRange(1, 256)
        self.block_size_spin.setValue(8)
        self.block_size_spin.setToolTip("局部区域块大小 (像素)")
        form.addRow("局部块大小:", self.block_size_spin)
        self.cif_channel_combo = QComboBox()
        self.cif_channel_combo.addItems(["灰度", "R 通道", "G 通道", "B 通道"])
        form.addRow("计算通道:", self.cif_channel_combo)
        self.cif_param_group.setLayout(form)
        self.left_layout.addWidget(self.cif_param_group)

    # ── SSIM 算法参数 ──
    def _build_ssim_params_group(self):
        self.ssim_param_group = QGroupBox("SSIM 参数")
        form = QFormLayout()
        self.ssim_win_spin = QSpinBox()
        self.ssim_win_spin.setRange(3, 51)
        self.ssim_win_spin.setValue(7)
        self.ssim_win_spin.setSingleStep(2)
        form.addRow("窗口大小:", self.ssim_win_spin)
        self.ssim_sigma_spin = QDoubleSpinBox()
        self.ssim_sigma_spin.setRange(0.1, 10.0)
        self.ssim_sigma_spin.setValue(1.5)
        self.ssim_sigma_spin.setSingleStep(0.1)
        form.addRow("Sigma:", self.ssim_sigma_spin)
        self.ssim_gauss_check = QCheckBox("高斯加权 (gaussian_weights)")
        self.ssim_gauss_check.setChecked(True)
        form.addRow(self.ssim_gauss_check)
        self.ssim_heatmap_check = QCheckBox("显示 SSIM 热力图")
        self.ssim_heatmap_check.setChecked(True)
        form.addRow(self.ssim_heatmap_check)
        self.ssim_param_group.setLayout(form)
        self.left_layout.addWidget(self.ssim_param_group)

    # ── 计算 / 科研插图 / 保存 / 导出 ──
    def _build_metric_action_group(self):
        self.metric_action_group = QGroupBox("操作")
        lay = QVBoxLayout()

        # 计算按钮行
        calc_row = QHBoxLayout()
        self.calc_cif_btn = QPushButton("计算 CIF")
        self.calc_cif_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.calc_cif_btn.clicked.connect(self._calc_cif)
        calc_row.addWidget(self.calc_cif_btn)
        self.calc_ssim_btn = QPushButton("计算 SSIM")
        self.calc_ssim_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.calc_ssim_btn.clicked.connect(self._calc_ssim)
        calc_row.addWidget(self.calc_ssim_btn)
        lay.addLayout(calc_row)

        # 科研插图按钮
        self.sci_fig_btn = QPushButton("生成科研插图 (原图 | PS | CLAHE)")
        self.sci_fig_btn.setStyleSheet("font-weight: bold; padding: 8px; background-color: #e8e8e8;")
        self.sci_fig_btn.clicked.connect(self._generate_scientific_fig)
        lay.addWidget(self.sci_fig_btn)

        # 保存行
        save_row = QHBoxLayout()
        self.save_cif_img_btn = QPushButton("保存 CIF 图")
        self.save_cif_img_btn.clicked.connect(self._save_cif_image)
        save_row.addWidget(self.save_cif_img_btn)
        self.save_ssim_img_btn = QPushButton("保存 SSIM 图")
        self.save_ssim_img_btn.clicked.connect(self._save_ssim_image)
        save_row.addWidget(self.save_ssim_img_btn)
        lay.addLayout(save_row)

        # CSV 导出行
        csv_row = QHBoxLayout()
        self.save_cif_csv_btn = QPushButton("导出 CIF CSV")
        self.save_cif_csv_btn.clicked.connect(self._save_cif_csv)
        csv_row.addWidget(self.save_cif_csv_btn)
        self.save_ssim_csv_btn = QPushButton("导出 SSIM CSV")
        self.save_ssim_csv_btn.clicked.connect(self._save_ssim_csv)
        csv_row.addWidget(self.save_ssim_csv_btn)
        lay.addLayout(csv_row)

        # 可复制的数值显示
        values_label = QLabel("计算结果 (可复制):")
        lay.addWidget(values_label)
        self.values_text = QTextEdit()
        self.values_text.setFixedHeight(60)
        self.values_text.setReadOnly(True)
        lay.addWidget(self.values_text)

        self.metric_action_group.setLayout(lay)
        self.left_layout.addWidget(self.metric_action_group)

    # ── 输出格式 (共享) ──
    def _build_output_group(self):
        g = QGroupBox("输出格式")
        form = QFormLayout()
        size_row = QHBoxLayout()
        self.fig_w = QDoubleSpinBox()
        self.fig_w.setRange(2, 20)
        self.fig_w.setValue(6)
        self.fig_w.setSingleStep(0.5)
        size_row.addWidget(QLabel("宽"))
        size_row.addWidget(self.fig_w)
        self.fig_h = QDoubleSpinBox()
        self.fig_h.setRange(2, 20)
        self.fig_h.setValue(4.5)
        self.fig_h.setSingleStep(0.5)
        size_row.addWidget(QLabel("高"))
        size_row.addWidget(self.fig_h)
        size_row.addWidget(QLabel("英寸"))
        form.addRow("尺寸:", size_row)
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setValue(300)
        self.dpi_spin.setSingleStep(50)
        form.addRow("DPI:", self.dpi_spin)
        self.fontsize_spin = QSpinBox()
        self.fontsize_spin.setRange(4, 24)
        self.fontsize_spin.setValue(8)
        self.fontsize_spin.setSingleStep(1)
        self.fontsize_spin.setToolTip("图中文字字号 (pt), 中文宋体, 英文 Times New Roman")
        form.addRow("字号 (pt):", self.fontsize_spin)
        self.xlabel_edit = QLineEdit("Pixel Value")
        form.addRow("X 轴标签:", self.xlabel_edit)
        self.ylabel_edit = QLineEdit("Count")
        form.addRow("Y 轴标签:", self.ylabel_edit)
        self.format_combo = QComboBox()
        self.format_combo.addItems(["PNG", "PDF", "SVG", "TIFF", "EPS"])
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("格式:"))
        fmt_row.addWidget(self.format_combo)
        form.addRow("输出格式:", fmt_row)
        g.setLayout(form)
        self.left_layout.addWidget(g)

    # ═══════════════════════════════════════════════════════════
    #  模式切换
    # ═══════════════════════════════════════════════════════════
    def _apply_style(self):
        set_academic_style(self.fontsize_spin.value())

    def _on_mode_changed(self):
        mid = self.mode_group.checkedId()
        is_hist = (mid == 0)
        is_cif = (mid == 1)
        is_ssim = (mid == 2)

        self.file_group.setVisible(is_hist)
        self.hist_param_group.setVisible(is_hist)
        self.hist_action_group.setVisible(is_hist)

        self.shared_img_group.setVisible(is_cif or is_ssim)
        self.cif_param_group.setVisible(is_cif)
        self.ssim_param_group.setVisible(is_ssim)
        self.metric_action_group.setVisible(is_cif or is_ssim)

        # 按钮显隐
        self.calc_cif_btn.setVisible(is_cif)
        self.save_cif_img_btn.setVisible(is_cif)
        self.save_cif_csv_btn.setVisible(is_cif)
        self.calc_ssim_btn.setVisible(is_ssim)
        self.save_ssim_img_btn.setVisible(is_ssim)
        self.save_ssim_csv_btn.setVisible(is_ssim)
        self.sci_fig_btn.setVisible(is_cif or is_ssim)

        self.canvas.fig.clear()
        self.canvas.draw()

        if is_hist:
            self.statusBar().showMessage("模式: 直方图分析 — 请添加图片")
        elif is_cif:
            self.statusBar().showMessage("模式: CIF — 请上传 原图 / PS / CLAHE 三张图")
        else:
            self.statusBar().showMessage("模式: SSIM — 请上传 原图 / PS / CLAHE 三张图")

    # ═══════════════════════════════════════════════════════════
    #  窗口缩放
    # ═══════════════════════════════════════════════════════════
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_timer.start()

    def _on_resized(self):
        if self.canvas.fig.axes:
            w, h = self.canvas.width(), self.canvas.height()
            if w > 10 and h > 10:
                dpi = self.canvas.fig.dpi
                self.canvas.fig.set_size_inches(w / dpi, h / dpi)
                self.canvas.fig.tight_layout(pad=0.5)
                self.canvas.draw()

    # ═══════════════════════════════════════════════════════════
    #  通用: 图片加载 / 工具
    # ═══════════════════════════════════════════════════════════
    def _open_image(self, path):
        try:
            try:
                img = Image.open(path)
            except OSError:
                with open(path, 'rb') as f:
                    img = Image.open(io.BytesIO(f.read()))
            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')
            return img
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"无法打开 {path}\n{e}")
            return None

    def _pil_to_qimage(self, pil_img):
        if pil_img.mode == 'RGB':
            w, h = pil_img.size
            return QImage(pil_img.tobytes(), w, h, 3 * w, QImage.Format_RGB888)
        elif pil_img.mode == 'L':
            w, h = pil_img.size
            return QImage(pil_img.tobytes(), w, h, w, QImage.Format_Grayscale8)
        return QImage()

    def _to_gray_arr(self, img):
        if img.mode == 'L':
            return np.array(img, dtype=np.float64)
        arr = np.array(img)
        return 0.299 * arr[:,:,0] + 0.587 * arr[:,:,1] + 0.114 * arr[:,:,2]

    def _get_channel_arr(self, img, channel_idx):
        arr = np.array(img)
        if arr.ndim == 2:
            return arr.astype(np.float64)
        if channel_idx == 0:
            return 0.299 * arr[:,:,0] + 0.587 * arr[:,:,1] + 0.114 * arr[:,:,2]
        return arr[:, :, channel_idx - 1].astype(np.float64)

    def _fit_canvas(self):
        w, h = self.canvas.width(), self.canvas.height()
        if w > 10 and h > 10:
            self.canvas.fig.set_size_inches(w / self.canvas.fig.dpi, h / self.canvas.fig.dpi)
        self.canvas.fig.tight_layout(pad=0.5)
        self.canvas.draw()

    def _save_figure_to_path(self, fig, path, fmt):
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=self.dpi_spin.value(),
                    bbox_inches='tight', facecolor='white', edgecolor='none', pad_inches=0.05)
        plt.close(fig)
        data = buf.getvalue()
        buf.close()
        if not data:
            raise RuntimeError("matplotlib 输出为空")
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)
        size = os.path.getsize(path)
        if size == 0:
            raise RuntimeError("写入后文件为空")
        return size

    def _show_save_success(self, path, size):
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Information)
        msg.setWindowTitle("保存成功")
        msg.setText(f"文件已保存至:\n{path}\n大小: {size:,} 字节")
        open_btn = msg.addButton("打开所在文件夹", QMessageBox.ActionRole)
        msg.addButton("确定", QMessageBox.AcceptRole)
        msg.exec_()
        if msg.clickedButton() == open_btn:
            os.startfile(os.path.dirname(os.path.abspath(path)))

    # ═══════════════════════════════════════════════════════════
    #  三槽位图像上传
    # ═══════════════════════════════════════════════════════════
    def _upload_slot(self, slot_name):
        title = {"original": "选择原图", "ps": "选择 PS 处理图", "clahe": "选择 CLAHE 处理图"}[slot_name]
        paths, _ = QFileDialog.getOpenFileNames(self, title, "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;所有文件 (*)")
        if not paths:
            return
        path = paths[0]
        img = self._open_image(path)
        if not img:
            return
        info = {'path': path, 'image': img, 'name': os.path.basename(path)}
        if slot_name == 'original':
            self.slot_original = info
            self.slot_orig_label.setText(info['name'])
            self.slot_orig_label.setStyleSheet("color: #000;")
        elif slot_name == 'ps':
            self.slot_ps = info
            self.slot_ps_label.setText(info['name'])
            self.slot_ps_label.setStyleSheet("color: #000;")
        elif slot_name == 'clahe':
            self.slot_clahe = info
            self.slot_clahe_label.setText(info['name'])
            self.slot_clahe_label.setStyleSheet("color: #000;")
        self.statusBar().showMessage(f"已加载 {slot_name}: {info['name']}")

    def _clear_slots(self):
        self.slot_original = None
        self.slot_ps = None
        self.slot_clahe = None
        self._cif_results = None
        self._ssim_results = None
        self.slot_orig_label.setText("未选择")
        self.slot_orig_label.setStyleSheet("color: #666;")
        self.slot_ps_label.setText("未选择")
        self.slot_ps_label.setStyleSheet("color: #666;")
        self.slot_clahe_label.setText("未选择")
        self.slot_clahe_label.setStyleSheet("color: #666;")
        self.values_text.clear()
        self.canvas.fig.clear()
        self.canvas.draw()
        self.statusBar().showMessage("已清空所有图片")

    # ═══════════════════════════════════════════════════════════
    #  直方图功能
    # ═══════════════════════════════════════════════════════════
    def _on_ymode_changed(self):
        labels = ["Count", "Probability Density", "Normalized Frequency"]
        self.ylabel_edit.setText(labels[self.yaxis_combo.currentIndex()])

    def _get_pixel_data(self, img_info):
        img = img_info['image']
        mode = self.channel_combo.currentIndex()
        arr = np.array(img)
        channels = []
        if mode == 0:
            gray = 0.299 * arr[:,:,0] + 0.587 * arr[:,:,1] + 0.114 * arr[:,:,2] if arr.ndim == 3 else arr.astype(np.float64)
            channels.append((gray.ravel(), 'Gray', '#000000'))
        elif mode == 1:
            if arr.ndim == 2:
                channels.append((arr.ravel(), 'Gray', '#000000'))
            else:
                for i, (lbl, clr) in enumerate(zip(['R', 'G', 'B'], ['#000000', '#555555', '#999999'])):
                    channels.append((arr[:, :, i].ravel(), lbl, clr))
        elif mode in (2, 3, 4):
            idx = mode - 2
            if arr.ndim == 2:
                channels.append((arr.ravel(), 'Gray', '#000000'))
            else:
                channels.append((arr[:, :, idx].ravel(), 'RGB'[idx], '#000000'))
        return channels

    def _draw_histogram_to_fig(self, fig, img_info):
        channels = self._get_pixel_data(img_info)
        bins = self.bins_spin.value()
        y_mode = self.yaxis_combo.currentIndex()
        show_fill = self.fill_check.isChecked()
        show_kde = self.kde_check.isChecked()
        show_cdf = self.cumulative_check.isChecked()
        log_yscale = self.log_check.isChecked()
        xlabel, ylabel = self.xlabel_edit.text().strip(), self.ylabel_edit.text().strip()
        fig.clear()
        if show_cdf:
            gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
            ax = fig.add_subplot(gs[0])
            ax_cdf = fig.add_subplot(gs[1], sharex=ax)
        else:
            ax = fig.add_subplot(111)
        density = (y_mode == 1)
        for data_1d, label, color in channels:
            hk = {'bins': bins, 'range': (0, 255), 'density': density,
                  'edgecolor': color, 'linewidth': 0.6,
                  'alpha': 0.6 if len(channels) > 1 else 0.85,
                  'fill': show_fill, 'cumulative': show_cdf,
                  'label': label if len(channels) > 1 else None, 'zorder': 2}
            if show_fill:
                hk['color'] = color
            counts, bin_edges, _ = ax.hist(data_1d, **hk)
            if show_kde and not show_cdf:
                try:
                    from scipy.ndimage import gaussian_filter1d
                    bc = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                    ax.plot(bc, gaussian_filter1d(counts, sigma=2), color=color, linewidth=1.0, zorder=3)
                except ImportError:
                    pass
            if show_cdf:
                sd = np.sort(data_1d)
                ax_cdf.plot(sd, np.arange(1, len(sd)+1) / len(sd), color=color, linewidth=0.8,
                            label=label if len(channels) > 1 else None)
                ax_cdf.set_ylim(0, 1.05)
                ax_cdf.set_ylabel("CDF")
        ax.set_xlim(0, 255)
        if log_yscale and not show_cdf:
            ax.set_yscale('log')
            ax.set_ylim(bottom=max(1, ax.get_ylim()[0]))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if show_cdf:
            plt.setp(ax.get_xticklabels(), visible=False)
            ax_cdf.set_xlabel(xlabel)
        if len(channels) > 1:
            ax.legend()
        ax.tick_params(direction='in', top=True, right=True)
        if show_cdf:
            ax_cdf.tick_params(direction='in', top=True, right=True)

    def _update_histogram(self):
        row = self.img_listwidget.currentRow()
        if row < 0 or row >= len(self.image_list):
            return
        self._apply_style()
        img_info = self.image_list[row]
        self._draw_histogram_to_fig(self.canvas.fig, img_info)
        w, h = self.canvas.width(), self.canvas.height()
        if w > 10 and h > 10:
            self.canvas.fig.set_size_inches(w / self.canvas.fig.dpi, h / self.canvas.fig.dpi)
        self.canvas.fig.tight_layout(pad=0.5)
        self.canvas.draw()
        channels = self._get_pixel_data(img_info)
        all_px = np.concatenate([d for d, _, _ in channels])
        self.statusBar().showMessage(
            f"{img_info['name']}  |  像素: {len(all_px):,}  |  "
            f"均值: {np.mean(all_px):.1f}  |  标准差: {np.std(all_px):.1f}")

    def _add_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择图片", "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;所有文件 (*)")
        for p in paths:
            img = self._open_image(p)
            if img:
                info = {'path': p, 'image': img, 'name': os.path.basename(p)}
                self.image_list.append(info)
                self.img_listwidget.addItem(info['name'])
                self.img_listwidget.setCurrentRow(len(self.image_list) - 1)

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder:
            return
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
        for fname in sorted(os.listdir(folder)):
            if os.path.splitext(fname)[1].lower() in exts:
                p = os.path.join(folder, fname)
                img = self._open_image(p)
                if img:
                    self.image_list.append({'path': p, 'image': img, 'name': fname})
                    self.img_listwidget.addItem(fname)

    def _clear_images(self):
        self.image_list.clear()
        self.img_listwidget.clear()
        self.thumb_label.setText("无预览")
        self.thumb_label.setPixmap(QPixmap())
        self.img_info_label.setText("")
        self.canvas.fig.clear()
        self.canvas.draw()

    def _on_image_selected(self, row):
        if row < 0 or row >= len(self.image_list):
            return
        info = self.image_list[row]
        img = info['image']
        thumb = img.copy()
        thumb.thumbnail((260, 120), Image.LANCZOS)
        if thumb.mode == 'L':
            thumb = thumb.convert('RGB')
        self.thumb_label.setPixmap(QPixmap.fromImage(self._pil_to_qimage(thumb)))
        arr = np.array(img)
        w, h = img.size
        if arr.ndim == 2:
            txt = f"模式: {img.mode}  |  {w}x{h}  |  灰度: [{arr.min()}, {arr.max()}]  均值: {arr.mean():.1f}  标准差: {arr.std():.1f}"
        else:
            txt = f"模式: {img.mode}  |  {w}x{h}\n"
            for i, ch in enumerate('RGB'):
                txt += f"{ch}: [{arr[:,:,i].min()}, {arr[:,:,i].max()}] 均值: {arr[:,:,i].mean():.1f}  标准差: {arr[:,:,i].std():.1f}\n"
        self.img_info_label.setText(txt.strip())
        self._update_histogram()

    def _save_histogram(self):
        row = self.img_listwidget.currentRow()
        if row < 0:
            QMessageBox.warning(self, "提示", "请先选择一张图片")
            return
        fmt = self.format_combo.currentText().lower()
        img_name = os.path.splitext(self.image_list[row]['name'])[0]
        default_dir = os.path.dirname(self.image_list[row]['path'])
        if not default_dir or not os.path.isdir(default_dir):
            default_dir = os.path.expanduser("~\\Desktop")
        path, _ = QFileDialog.getSaveFileName(self, "保存直方图",
            os.path.join(default_dir, f"{img_name}_histogram.{fmt}"),
            f"{fmt.upper()} 文件 (*.{fmt});;所有文件 (*)")
        if not path:
            return
        try:
            save_fig = Figure(facecolor='white')
            self._apply_style()
            self._draw_histogram_to_fig(save_fig, self.image_list[row])
            save_fig.set_size_inches(self.fig_w.value(), self.fig_h.value())
            size = self._save_figure_to_path(save_fig, path, fmt)
            self._show_save_success(path, size)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"{type(e).__name__}: {e}")

    def _save_csv(self):
        row = self.img_listwidget.currentRow()
        if row < 0:
            QMessageBox.warning(self, "提示", "请先选择一张图片")
            return
        img_name = os.path.splitext(self.image_list[row]['name'])[0]
        path, _ = QFileDialog.getSaveFileName(self, "导出 CSV", f"{img_name}_histogram.csv",
                                               "CSV 文件 (*.csv);;所有文件 (*)")
        if not path:
            return
        channels = self._get_pixel_data(self.image_list[row])
        bins = self.bins_spin.value()
        density = (self.yaxis_combo.currentIndex() == 1)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv_mod.writer(f)
            header = ["Bin_Start", "Bin_End", "Bin_Center"]
            for _, label, _ in channels:
                header.append(f"{label}_Density" if density else f"{label}_Count")
            w.writerow(header)
            all_counts, all_edges = [], []
            for d, _, _ in channels:
                c, e = np.histogram(d, bins=bins, range=(0, 255), density=density)
                all_counts.append(c)
                all_edges.append(e)
            edges = all_edges[0]
            for i in range(bins):
                r = [f"{edges[i]:.1f}", f"{edges[i+1]:.1f}", f"{0.5*(edges[i]+edges[i+1]):.1f}"]
                for c in all_counts:
                    r.append(f"{c[i]:.6f}" if density else str(int(c[i])))
                w.writerow(r)
        self.statusBar().showMessage(f"CSV 已导出至 {path}")

    # ═══════════════════════════════════════════════════════════
    #  CIF 功能
    # ═══════════════════════════════════════════════════════════
    def _compute_rms_contrast(self, arr, block_size):
        h, w = arr.shape[:2]
        stds = []
        for i in range(0, h - block_size + 1, block_size):
            for j in range(0, w - block_size + 1, block_size):
                stds.append(np.std(arr[i:i+block_size, j:j+block_size].astype(np.float64)))
        return float(np.mean(stds)) if stds else 0.0

    def _calc_cif(self):
        if not self.slot_original:
            QMessageBox.warning(self, "提示", "请至少上传原图")
            return
        if not self.slot_ps and not self.slot_clahe:
            QMessageBox.warning(self, "提示", "请至少上传一张处理后的图片 (PS 或 CLAHE)")
            return
        self._apply_style()
        block_size = self.block_size_spin.value()
        ch_idx = self.cif_channel_combo.currentIndex()
        ch_name = self.cif_channel_combo.currentText()

        orig_arr = self._get_channel_arr(self.slot_original['image'], ch_idx)
        c_orig = self._compute_rms_contrast(orig_arr, block_size)

        c_ps = None; cif_ps = None
        c_clahe = None; cif_clahe = None
        if self.slot_ps:
            ps_arr = self._get_channel_arr(self.slot_ps['image'], ch_idx)
            c_ps = self._compute_rms_contrast(ps_arr, block_size)
            cif_ps = c_ps / c_orig if c_orig > 0 else float('inf')
        if self.slot_clahe:
            clahe_arr = self._get_channel_arr(self.slot_clahe['image'], ch_idx)
            c_clahe = self._compute_rms_contrast(clahe_arr, block_size)
            cif_clahe = c_clahe / c_orig if c_orig > 0 else float('inf')

        self._cif_results = {
            'c_orig': c_orig, 'c_ps': c_ps, 'c_clahe': c_clahe,
            'cif_ps': cif_ps, 'cif_clahe': cif_clahe,
            'ch_name': ch_name, 'block_size': block_size,
        }

        # 可复制的数值
        lines = [f"C_original = {c_orig:.4f}"]
        if c_ps is not None:
            lines.append(f"C_PS = {c_ps:.4f}  →  CIF_PS = {cif_ps:.4f}")
        if c_clahe is not None:
            lines.append(f"C_CLAHE = {c_clahe:.4f}  →  CIF_CLAHE = {cif_clahe:.4f}")
        self.values_text.setPlainText('\n'.join(lines))

        # 画布: CIF 柱状图
        fig = self.canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)
        bar_labels = ['Original']
        bar_vals = [1.0]  # 原图 CIF = 1.0 作为基准
        bar_colors = ['#000000']
        if cif_ps is not None:
            bar_labels.append('PS'); bar_vals.append(cif_ps); bar_colors.append('#555555')
        if cif_clahe is not None:
            bar_labels.append('CLAHE'); bar_vals.append(cif_clahe); bar_colors.append('#999999')
        x = np.arange(len(bar_vals))
        ax.bar(x, bar_vals, color=bar_colors, edgecolor='black', linewidth=0.5)
        ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.set_ylabel("CIF (Contrast Improvement Factor)")
        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels)
        ax.tick_params(direction='in', top=True, right=True)
        for xi, vi in zip(x, bar_vals):
            ax.text(xi, vi, f'{vi:.4f}', ha='center', va='bottom')
        self._fit_canvas()

        status = f"C_original={c_orig:.4f}"
        if cif_ps is not None:
            status += f"  |  CIF_PS={cif_ps:.4f}"
        if cif_clahe is not None:
            status += f"  |  CIF_CLAHE={cif_clahe:.4f}"
        self.statusBar().showMessage(f"{status}  |  {ch_name}  block={block_size}")

    def _draw_cif_bar_to_fig(self, fig):
        fig.clear()
        r = self._cif_results
        ax = fig.add_subplot(111)
        bar_labels = ['Original']
        bar_vals = [1.0]  # 原图 CIF = 1.0
        bar_colors = ['#000000']
        if r['cif_ps'] is not None:
            bar_labels.append('PS'); bar_vals.append(r['cif_ps']); bar_colors.append('#555555')
        if r['cif_clahe'] is not None:
            bar_labels.append('CLAHE'); bar_vals.append(r['cif_clahe']); bar_colors.append('#999999')
        x = np.arange(len(bar_vals))
        ax.bar(x, bar_vals, color=bar_colors, edgecolor='black', linewidth=0.5)
        ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.set_ylabel("CIF (Contrast Improvement Factor)")
        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels)
        ax.tick_params(direction='in', top=True, right=True)
        for xi, vi in zip(x, bar_vals):
            ax.text(xi, vi, f'{vi:.4f}', ha='center', va='bottom')

    def _save_cif_image(self):
        if not self._cif_results:
            QMessageBox.warning(self, "提示", "请先计算 CIF")
            return
        fmt = self.format_combo.currentText().lower()
        path, _ = QFileDialog.getSaveFileName(self, "保存 CIF 结果图",
            os.path.join(os.path.expanduser("~\\Desktop"), f"CIF_result.{fmt}"),
            f"{fmt.upper()} 文件 (*.{fmt});;所有文件 (*)")
        if not path:
            return
        try:
            save_fig = Figure(facecolor='white')
            self._apply_style()
            self._draw_cif_bar_to_fig(save_fig)
            save_fig.set_size_inches(self.fig_w.value(), self.fig_h.value())
            size = self._save_figure_to_path(save_fig, path, fmt)
            self._show_save_success(path, size)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"{type(e).__name__}: {e}")

    def _save_cif_csv(self):
        if not self._cif_results:
            QMessageBox.warning(self, "提示", "请先计算 CIF")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出 CIF 数据",
            os.path.join(os.path.expanduser("~\\Desktop"), "CIF_result.csv"),
            "CSV 文件 (*.csv);;所有文件 (*)")
        if not path:
            return
        r = self._cif_results
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv_mod.writer(f)
            w.writerow(["Image", "Channel", "Block_Size", "C_original", "C_processed", "CIF"])
            w.writerow(["PS", r['ch_name'], r['block_size'], f"{r['c_orig']:.6f}", f"{r['c_ps']:.6f}", f"{r['cif_ps']:.6f}"])
            w.writerow(["CLAHE", r['ch_name'], r['block_size'], f"{r['c_orig']:.6f}", f"{r['c_clahe']:.6f}", f"{r['cif_clahe']:.6f}"])
        self.statusBar().showMessage(f"CIF CSV 已导出至 {path}")

    # ═══════════════════════════════════════════════════════════
    #  SSIM 功能
    # ═══════════════════════════════════════════════════════════
    def _calc_ssim(self):
        if not self.slot_original:
            QMessageBox.warning(self, "提示", "请至少上传原图")
            return
        if not self.slot_ps and not self.slot_clahe:
            QMessageBox.warning(self, "提示", "请至少上传一张处理后的图片 (PS 或 CLAHE)")
            return
        self._apply_style()
        win_size = self.ssim_win_spin.value()
        sigma = self.ssim_sigma_spin.value()
        gauss_w = self.ssim_gauss_check.isChecked()
        show_heatmap = self.ssim_heatmap_check.isChecked()

        ref_gray = self._to_gray_arr(self.slot_original['image'])

        results = []
        if self.slot_ps:
            test_gray = self._to_gray_arr(self.slot_ps['image'])
            min_h = min(ref_gray.shape[0], test_gray.shape[0])
            min_w = min(ref_gray.shape[1], test_gray.shape[1])
            try:
                val, smap = compute_ssim(ref_gray[:min_h,:min_w], test_gray[:min_h,:min_w],
                                         win_size=win_size, data_range=255,
                                         gaussian_weights=gauss_w, sigma=sigma)
            except Exception as e:
                QMessageBox.warning(self, "计算错误", f"PS 图计算失败\n{e}")
                return
            results.append({'name': 'PS', 'ssim': val, 'map': smap})
        if self.slot_clahe:
            test_gray = self._to_gray_arr(self.slot_clahe['image'])
            min_h = min(ref_gray.shape[0], test_gray.shape[0])
            min_w = min(ref_gray.shape[1], test_gray.shape[1])
            try:
                val, smap = compute_ssim(ref_gray[:min_h,:min_w], test_gray[:min_h,:min_w],
                                         win_size=win_size, data_range=255,
                                         gaussian_weights=gauss_w, sigma=sigma)
            except Exception as e:
                QMessageBox.warning(self, "计算错误", f"CLAHE 图计算失败\n{e}")
                return
            results.append({'name': 'CLAHE', 'ssim': val, 'map': smap})

        self._ssim_results = {
            'results': results,
            'win_size': win_size, 'sigma': sigma, 'gauss': gauss_w,
            'ref_name': self.slot_original['name'],
        }

        # 可复制的数值
        txt = f"Reference: {self.slot_original['name']}\n"
        for r in results:
            txt += f"{r['name']}: SSIM = {r['ssim']:.2f}\n"
        self.values_text.setPlainText(txt.strip())

        # 画布
        if show_heatmap:
            fig = self.canvas.fig
            fig.clear()
            gs = fig.add_gridspec(1, 2, wspace=0.2)
            for i, r in enumerate(results):
                ax = fig.add_subplot(gs[i])
                im = ax.imshow(r['map'], cmap='RdBu_r', vmin=0, vmax=1)
                ax.set_title(f"({chr(98+i)}) {r['name']}\nSSIM = {r['ssim']:.2f}")
                ax.tick_params(direction='in', top=True, right=True)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            fig = self.canvas.fig
            fig.clear()
            ax = fig.add_subplot(111)
            x = np.arange(len(results))
            vals = [r['ssim'] for r in results]
            names = [r['name'] for r in results]
            ax.bar(x, vals, color='#000000', edgecolor='black', linewidth=0.5)
            ax.set_ylabel("SSIM")
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(names)
            ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.tick_params(direction='in', top=True, right=True)
            for xi, vi in zip(x, vals):
                ax.text(xi, vi + 0.01, f'{vi:.4f}', ha='center', va='bottom')

        self._fit_canvas()

        parts = [f"{r['name']}: SSIM={r['ssim']:.2f}" for r in results]
        self.statusBar().showMessage("  |  ".join(parts))

    def _save_ssim_image(self):
        if not self._ssim_results:
            QMessageBox.warning(self, "提示", "请先计算 SSIM")
            return
        fmt = self.format_combo.currentText().lower()
        path, _ = QFileDialog.getSaveFileName(self, "保存 SSIM 结果图",
            os.path.join(os.path.expanduser("~\\Desktop"), f"SSIM_result.{fmt}"),
            f"{fmt.upper()} 文件 (*.{fmt});;所有文件 (*)")
        if not path:
            return
        try:
            save_fig = Figure(facecolor='white')
            self._apply_style()
            results = self._ssim_results['results']
            show_heatmap = self.ssim_heatmap_check.isChecked()
            if show_heatmap:
                gs = save_fig.add_gridspec(1, 2, wspace=0.2)
                for i, r in enumerate(results):
                    ax = save_fig.add_subplot(gs[i])
                    im = ax.imshow(r['map'], cmap='RdBu_r', vmin=0, vmax=1)
                    ax.set_title(f"({chr(98+i)}) {r['name']}\nSSIM = {r['ssim']:.2f}")
                    ax.tick_params(direction='in', top=True, right=True)
                    save_fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                ax = save_fig.add_subplot(111)
                x = np.arange(len(results))
                vals = [r['ssim'] for r in results]
                names = [r['name'] for r in results]
                ax.bar(x, vals, color='#000000', edgecolor='black', linewidth=0.5)
                ax.set_ylabel("SSIM"); ax.set_ylim(0, 1.05)
                ax.set_xticks(x); ax.set_xticklabels(names)
                ax.axhline(y=1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
                ax.tick_params(direction='in', top=True, right=True)
                for xi, vi in zip(x, vals):
                    ax.text(xi, vi + 0.01, f'{vi:.4f}', ha='center', va='bottom')
            save_fig.set_size_inches(self.fig_w.value(), self.fig_h.value())
            size = self._save_figure_to_path(save_fig, path, fmt)
            self._show_save_success(path, size)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"{type(e).__name__}: {e}")

    def _save_ssim_csv(self):
        if not self._ssim_results:
            QMessageBox.warning(self, "提示", "请先计算 SSIM")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出 SSIM 数据",
            os.path.join(os.path.expanduser("~\\Desktop"), "SSIM_result.csv"),
            "CSV 文件 (*.csv);;所有文件 (*)")
        if not path:
            return
        s = self._ssim_results
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv_mod.writer(f)
            w.writerow(["Reference", "Test", "SSIM", "Win_Size", "Sigma", "Gaussian_Weights"])
            for r in s['results']:
                w.writerow([s['ref_name'], r['name'], f"{r['ssim']:.8f}",
                            s['win_size'], s['sigma'], s['gauss']])
        self.statusBar().showMessage(f"SSIM CSV 已导出至 {path}")

    # ═══════════════════════════════════════════════════════════
    #  科研插图: 原图 | PS | CLAHE 并排,底部标注指标值
    # ═══════════════════════════════════════════════════════════
    def _generate_scientific_fig(self):
        if not self.slot_original:
            QMessageBox.warning(self, "提示", "请至少上传原图")
            return
        if not self.slot_ps and not self.slot_clahe:
            QMessageBox.warning(self, "提示", "请至少上传一张处理后的图片 (PS 或 CLAHE)")
            return

        mid = self.mode_group.checkedId()
        is_cif = (mid == 1)

        # 先确保已计算
        if is_cif and not self._cif_results:
            self._calc_cif()
        elif not is_cif and not self._ssim_results:
            self._calc_ssim()

        self._apply_style()
        fig = self.canvas.fig
        fig.clear()

        # 动态收集有效的图和标注
        slots = [self.slot_original]
        fig_labels = ['(a) Original']
        metric_lines = ['']

        if self.slot_ps:
            slots.append(self.slot_ps)
            fig_labels.append('(b) Photoshop')
            metric_lines.append('')
        if self.slot_clahe:
            slots.append(self.slot_clahe)
            fig_labels.append('(c) CLAHE' if self.slot_ps else '(b) CLAHE')
            metric_lines.append('')

        n = len(slots)

        if is_cif and self._cif_results:
            r = self._cif_results
            metric_lines[0] = f"RMS Contrast = {r['c_orig']:.2f}"
            idx = 1
            if self.slot_ps:
                metric_lines[idx] = f"CIF = {r['cif_ps']:.2f}"; idx += 1
            if self.slot_clahe:
                metric_lines[idx] = f"CIF = {r['cif_clahe']:.2f}"
            metric_label = "CIF"
        elif self._ssim_results:
            metric_lines[0] = "Reference"
            for i, r in enumerate(self._ssim_results['results']):
                metric_lines[i + 1] = f"SSIM = {r['ssim']:.2f}"
            metric_label = "SSIM"
        else:
            self.statusBar().showMessage("请先计算指标")
            return

        # 绘制 1xN 并排图
        for i, (slot, label, mline) in enumerate(zip(slots, fig_labels, metric_lines)):
            ax = fig.add_subplot(1, n, i + 1)
            gray = self._to_gray_arr(slot['image'])
            ax.imshow(gray, cmap='gray', vmin=0, vmax=255)
            ax.axis('off')
            title_text = label
            if mline:
                title_text += f"\n{mline}"
            ax.set_title(title_text, pad=4)

        fig.tight_layout(pad=1.0)
        self._fit_canvas()

        # 更新可复制数值
        lines = [f"{l}: {m}" if m else l for l, m in zip(fig_labels, metric_lines)]
        self.values_text.setPlainText('\n'.join(lines))
        self.statusBar().showMessage(f"科研插图已生成 ({metric_label})  — 点击上方保存按钮可导出")

    def _save_scientific_fig(self):
        if not self.slot_original:
            QMessageBox.warning(self, "提示", "请先上传图片并生成科研插图")
            return
        mid = self.mode_group.checkedId()
        is_cif = (mid == 1)
        # 确保已计算
        if is_cif and not self._cif_results:
            QMessageBox.warning(self, "提示", "请先计算 CIF 或生成科研插图")
            return
        if not is_cif and not self._ssim_results:
            QMessageBox.warning(self, "提示", "请先计算 SSIM 或生成科研插图")
            return

        fmt = self.format_combo.currentText().lower()
        path, _ = QFileDialog.getSaveFileName(self, "保存科研插图",
            os.path.join(os.path.expanduser("~\\Desktop"), f"scientific_fig.{fmt}"),
            f"{fmt.upper()} 文件 (*.{fmt});;所有文件 (*)")
        if not path:
            return
        try:
            # 重新绘制到独立 figure 并保存
            save_fig = Figure(facecolor='white')
            self._apply_style()

            slots = [self.slot_original]
            fig_labels = ['(a) Original']
            metric_lines = ['']
            if self.slot_ps:
                slots.append(self.slot_ps)
                fig_labels.append('(b) Photoshop')
                metric_lines.append('')
            if self.slot_clahe:
                slots.append(self.slot_clahe)
                fig_labels.append('(c) CLAHE' if self.slot_ps else '(b) CLAHE')
                metric_lines.append('')
            n = len(slots)

            if is_cif and self._cif_results:
                r = self._cif_results
                metric_lines[0] = f"RMS Contrast = {r['c_orig']:.2f}"
                idx = 1
                if self.slot_ps:
                    metric_lines[idx] = f"CIF = {r['cif_ps']:.2f}"; idx += 1
                if self.slot_clahe:
                    metric_lines[idx] = f"CIF = {r['cif_clahe']:.2f}"
            elif self._ssim_results:
                metric_lines[0] = "Reference"
                for i, r in enumerate(self._ssim_results['results']):
                    metric_lines[i + 1] = f"SSIM = {r['ssim']:.2f}"

            for i, (slot, label, mline) in enumerate(zip(slots, fig_labels, metric_lines)):
                ax = save_fig.add_subplot(1, n, i + 1)
                gray = self._to_gray_arr(slot['image'])
                ax.imshow(gray, cmap='gray', vmin=0, vmax=255)
                ax.axis('off')
                title_text = label
                if mline:
                    title_text += f"\n{mline}"
                ax.set_title(title_text, pad=4)

            save_fig.set_size_inches(self.fig_w.value(), self.fig_h.value())
            save_fig.tight_layout(pad=1.0)
            size = self._save_figure_to_path(save_fig, path, fmt)
            self._show_save_success(path, size)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"{type(e).__name__}: {e}")


# ═══════════════════════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    set_academic_style()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei", 9))
    window = ImageAnalysisApp()
    window.show()
    sys.exit(app.exec_())