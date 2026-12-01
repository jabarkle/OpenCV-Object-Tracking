"""Widget that displays frames, maps clicks to image coords, draws overlays."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import QWidget

from core.tracker import TrackedObject


class VideoView(QWidget):
    """Aspect-fit frame display. Emits clicks in image-pixel coordinates."""

    clicked = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image: QImage | None = None
        self._frame_size: tuple[int, int] = (0, 0)  # (w, h)
        self._objects: list[TrackedObject] = []
        self.setMinimumSize(480, 320)
        self.setCursor(Qt.CursorShape.CrossCursor)

    # -- data in ---------------------------------------------------------------

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._frame_size = (w, h)
        self._image = QImage(rgb.data, w, h, rgb.strides[0],
                             QImage.Format.Format_RGB888).copy()
        self.update()

    def set_objects(self, objects: list[TrackedObject]) -> None:
        self._objects = objects
        self.update()

    def clear(self) -> None:
        self._image = None
        self._objects = []
        self.update()

    # -- geometry ---------------------------------------------------------------

    def _display_rect(self) -> QRectF | None:
        """Where the aspect-fit image lands inside the widget."""
        if self._image is None or self._frame_size[0] == 0:
            return None
        fw, fh = self._frame_size
        scale = min(self.width() / fw, self.height() / fh)
        dw, dh = fw * scale, fh * scale
        return QRectF((self.width() - dw) / 2, (self.height() - dh) / 2, dw, dh)

    def mousePressEvent(self, event) -> None:
        rect = self._display_rect()
        if rect is None or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        if not rect.contains(pos):
            return
        fw, fh = self._frame_size
        ix = int((pos.x() - rect.x()) / rect.width() * fw)
        iy = int((pos.y() - rect.y()) / rect.height() * fh)
        self.clicked.emit(min(ix, fw - 1), min(iy, fh - 1))

    # -- painting -----------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#15171c"))
        rect = self._display_rect()
        if self._image is None or rect is None:
            painter.setPen(QColor("#5c6370"))
            painter.setFont(QFont("Sans", 13))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Open or drop an image / video,\nthen click an object to track it")
            painter.end()
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self._image)

        fw, _ = self._frame_size
        scale = rect.width() / fw
        font = QFont("Sans", 9)
        font.setBold(True)
        painter.setFont(font)
        for obj in self._objects:
            bx, by, bw, bh = obj.bbox
            box = QRectF(rect.x() + bx * scale, rect.y() + by * scale,
                         bw * scale, bh * scale)
            b, g, r = obj.color
            color = QColor(255, 80, 80) if obj.lost else QColor(r, g, b)
            pen = QPen(color, 2)
            if obj.lost:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(box)

            label = f"#{obj.id} LOST" if obj.lost else f"#{obj.id}"
            metrics = painter.fontMetrics()
            tw = metrics.horizontalAdvance(label) + 10
            th = metrics.height() + 4
            tag = QRectF(box.x(), max(0.0, box.y() - th), tw, th)
            painter.fillRect(tag, color)
            painter.setPen(QColor("#15171c"))
            painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)
        painter.end()
