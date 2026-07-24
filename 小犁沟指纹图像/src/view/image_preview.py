# src/view/image_preview.py
"""
自定义图像预览组件
支持缩放、拖动、同步和十字准线
"""

import numpy as np
from PyQt5.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsLineItem
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QPen, QColor


class ImagePreviewWidget(QGraphicsView):
    """自定义图像预览组件，支持缩放、拖动和同步"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self._scale = 1.0
        self._min_scale = 0.1
        self._max_scale = 10.0
        self._syncing = False
        self._sync_partner = None
        self._panning = False
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet("background-color: #2b2b2b;")
        self.setMouseTracking(True)
        self.viewport().setCursor(Qt.ArrowCursor)

        # 十字准线
        self._crosshair_h = QGraphicsLineItem()
        self._crosshair_v = QGraphicsLineItem()
        pen = QPen(QColor(255, 50, 50), 1, Qt.DashLine)
        pen.setCosmetic(True)
        self._crosshair_h.setPen(pen)
        self._crosshair_v.setPen(pen)
        self._crosshair_h.setZValue(100)
        self._crosshair_v.setZValue(100)
        self._scene.addItem(self._crosshair_h)
        self._scene.addItem(self._crosshair_v)
        self._crosshair_h.setVisible(False)
        self._crosshair_v.setVisible(False)

    def setSyncPartner(self, partner):
        self._sync_partner = partner

    def setImage(self, image):
        if image is None:
            self._pixmap_item.setPixmap(QPixmap())
            return
        if len(image.shape) == 2:
            h, w = image.shape
            qimg = QImage(image.data, w, h, w, QImage.Format_Grayscale8)
        else:
            h, w, ch = image.shape
            rgb = image[:, :, ::-1].copy()
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self._pixmap_item.setPixmap(pixmap)
        self.setSceneRect(self._pixmap_item.boundingRect())
        self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self._scale = 1.0

    # ---- 缩放 ----

    def wheelEvent(self, event):
        if self._syncing:
            return
        delta = event.angleDelta().y()
        factor = 1.25 if delta > 0 else 0.8
        self._applyZoom(factor)

    def _applyZoom(self, factor):
        new_scale = self._scale * factor
        if self._min_scale <= new_scale <= self._max_scale:
            center = self.mapToScene(self.viewport().rect().center())
            self.scale(factor, factor)
            self._scale = new_scale
            new_center = self.mapToScene(self.viewport().rect().center())
            delta = new_center - center
            self.translate(delta.x(), delta.y())
            self._syncView()

    # ---- 同步 ----

    def _syncView(self):
        if self._sync_partner and not self._sync_partner._syncing:
            self._sync_partner._syncing = True
            if self._sync_partner._scale != self._scale:
                factor = self._scale / self._sync_partner._scale
                self._sync_partner.scale(factor, factor)
                self._sync_partner._scale = self._scale
            center = self.mapToScene(self.viewport().rect().center())
            self._sync_partner.centerOn(center)
            self._sync_partner._syncing = False

    # ---- 拖动 ----

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._panning = True
            self._last_mouse_pos = event.pos()
            self._hscroll_base = self.horizontalScrollBar().value()
            self._vscroll_base = self.verticalScrollBar().value()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._panning = False
        super().mouseReleaseEvent(event)

    # ---- 十字准线 ----

    def _updateCrosshair(self, scene_pos):
        rect = self._scene.sceneRect()
        x = scene_pos.x()
        y = scene_pos.y()
        self._crosshair_h.setLine(rect.left(), y, rect.right(), y)
        self._crosshair_v.setLine(x, rect.top(), x, rect.bottom())
        self._crosshair_h.setVisible(True)
        self._crosshair_v.setVisible(True)

    def _hideCrosshair(self):
        self._crosshair_h.setVisible(False)
        self._crosshair_v.setVisible(False)

    # ---- 鼠标移动 ----

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        scene_pos = self.mapToScene(event.pos())
        self._updateCrosshair(scene_pos)
        if self._sync_partner:
            self._sync_partner._updateCrosshair(scene_pos)
        if self._panning and not self._syncing:
            delta = event.pos() - self._last_mouse_pos
            self.horizontalScrollBar().setValue(self._hscroll_base - delta.x())
            self.verticalScrollBar().setValue(self._vscroll_base - delta.y())
            self._syncView()
        self.viewport().setCursor(Qt.ArrowCursor)

    def leaveEvent(self, event):
        self._hideCrosshair()
        if self._sync_partner:
            self._sync_partner._hideCrosshair()
        super().leaveEvent(event)

    # ---- 复位与自适应 ----

    def resetZoom(self):
        self._scale = 1.0
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self._syncView()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._scale == 1.0:
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)