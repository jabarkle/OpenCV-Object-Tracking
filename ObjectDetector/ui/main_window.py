"""Main application window: toolbar, video canvas, playback and tracking wiring."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QLabel, QMainWindow, QMessageBox, QSlider,
    QToolBar, QWidget, QSizePolicy,
)

from core.segmenter import bbox_from_click
from core.tracker import ALGORITHMS, MultiTracker
from core.video_source import VideoSource
from ui.video_view import VideoView

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v", ".wmv"}
FILE_FILTER = (
    "Media files (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff "
    "*.mp4 *.avi *.mkv *.mov *.webm *.m4v *.wmv);;All files (*)"
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Click-to-Track")
        self.resize(1100, 720)
        self.setAcceptDrops(True)

        self.source: VideoSource | None = None
        self.tracker = MultiTracker("CSRT")
        self.current_frame: np.ndarray | None = None
        self.current_index = 0
        self._slider_pressed = False

        self.view = VideoView()
        self.view.clicked.connect(self.on_view_clicked)
        self.setCentralWidget(self.view)

        self._build_toolbar()
        self.status = self.statusBar()
        self._set_status("No file loaded")

    # -- UI construction ---------------------------------------------------------

    def _build_toolbar(self) -> None:
        bar = QToolBar("Main")
        bar.setMovable(False)
        self.addToolBar(bar)

        self.open_action = QAction("Open…", self)
        self.open_action.setShortcut(QKeySequence("O"))
        self.open_action.triggered.connect(self.open_dialog)
        bar.addAction(self.open_action)

        self.play_action = QAction("Play", self)
        self.play_action.setShortcut(QKeySequence(Qt.Key.Key_Space))
        self.play_action.setEnabled(False)
        self.play_action.triggered.connect(self.toggle_play)
        bar.addAction(self.play_action)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        bar.addWidget(self.slider)

        self.time_label = QLabel("--:-- / --:--")
        self.time_label.setObjectName("timeLabel")
        bar.addWidget(self.time_label)

        bar.addSeparator()
        bar.addWidget(QLabel(" Tracker "))
        self.algo_combo = QComboBox()
        self.algo_combo.addItems(ALGORITHMS)
        self.algo_combo.currentTextChanged.connect(self.on_algorithm_changed)
        bar.addWidget(self.algo_combo)

        self.clear_action = QAction("Clear boxes", self)
        self.clear_action.setShortcut(QKeySequence("C"))
        self.clear_action.triggered.connect(self.clear_boxes)
        bar.addAction(self.clear_action)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        hint = QLabel("Click an object to track it")
        hint.setObjectName("hintLabel")
        bar.addWidget(hint)

    # -- file loading ---------------------------------------------------------------

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open image or video", "", FILE_FILTER)
        if path:
            self.load_path(path)

    def load_path(self, path: str) -> None:
        ext = Path(path).suffix.lower()
        if ext in IMAGE_EXTS:
            self._load_image(path)
        elif ext in VIDEO_EXTS:
            self._load_video(path)
        else:
            QMessageBox.warning(self, "Unsupported file",
                                f"Don't know how to open {Path(path).name}")

    def _close_source(self) -> None:
        if self.source is not None:
            self.source.stop()
            self.source = None

    def _load_image(self, path: str) -> None:
        frame = cv2.imread(path)
        if frame is None:
            QMessageBox.warning(self, "Error", f"Could not read image: {Path(path).name}")
            return
        self._close_source()
        self.tracker.clear()
        self.current_frame = frame
        self.current_index = 0
        self.view.set_frame(frame)
        self.view.set_objects(self.tracker.objects)
        self.play_action.setEnabled(False)
        self.slider.setEnabled(False)
        self.time_label.setText("--:-- / --:--")
        h, w = frame.shape[:2]
        self._file_info = f"{Path(path).name}  •  {w}×{h}  •  image"
        self._set_status(self._file_info)

    def _load_video(self, path: str) -> None:
        try:
            source = VideoSource(path)
        except IOError as exc:
            QMessageBox.warning(self, "Error", str(exc))
            return
        self._close_source()
        self.tracker.clear()
        self.view.set_objects(self.tracker.objects)
        self.source = source
        source.frame_ready.connect(self.on_frame)
        source.finished_playback.connect(self.on_playback_finished)
        self.play_action.setEnabled(True)
        self.play_action.setText("Play")
        self.slider.setEnabled(True)
        self.slider.setRange(0, max(0, source.frame_count - 1))
        self.slider.setValue(0)
        self._file_info = (f"{Path(path).name}  •  {source.width}×{source.height}"
                           f"  •  {source.fps:.0f} fps")
        self._set_status(self._file_info)
        source.start()

    # -- playback --------------------------------------------------------------------

    def toggle_play(self) -> None:
        if self.source is None:
            return
        if self.source.playing:
            self.source.pause()
            self.play_action.setText("Play")
        else:
            # Restart from the top if we're at the end.
            if self.current_index >= self.source.frame_count - 1:
                self.source.seek(0)
            self.source.play()
            self.play_action.setText("Pause")

    @Slot(np.ndarray, int)
    def on_frame(self, frame: np.ndarray, index: int) -> None:
        seeked = abs(index - self.current_index) > 1
        self.current_frame = frame
        self.current_index = index
        if seeked:
            # Correlation trackers assume frame-to-frame continuity; re-seed
            # them at the new position instead of feeding a discontinuity.
            self.tracker.reinit_all(frame)
        else:
            self.tracker.update(frame)
        self.view.set_frame(frame)
        self.view.set_objects(self.tracker.objects)
        if not self._slider_pressed:
            self.slider.blockSignals(True)
            self.slider.setValue(index)
            self.slider.blockSignals(False)
        self._update_time_label(index)
        self._update_tracking_status()

    def on_playback_finished(self) -> None:
        self.play_action.setText("Play")

    def _on_slider_pressed(self) -> None:
        self._slider_pressed = True

    def _on_slider_released(self) -> None:
        self._slider_pressed = False
        if self.source is not None:
            self.source.seek(self.slider.value())

    # -- tracking ---------------------------------------------------------------------

    @Slot(int, int)
    def on_view_clicked(self, x: int, y: int) -> None:
        if self.current_frame is None:
            return
        was_playing = self.source is not None and self.source.playing
        if was_playing:
            self.source.pause()
        self.setCursor(Qt.CursorShape.WaitCursor)
        self._set_status("Segmenting…")
        try:
            bbox = bbox_from_click(self.current_frame, x, y)
            self.tracker.add(self.current_frame, bbox)
        finally:
            self.unsetCursor()
        self.view.set_objects(self.tracker.objects)
        self._update_tracking_status()
        if was_playing:
            self.source.play()

    def on_algorithm_changed(self, name: str) -> None:
        self.tracker.algorithm = name
        if self.current_frame is not None and self.tracker.objects:
            # Rebuild existing trackers with the new algorithm at their
            # current positions.
            self.tracker.reinit_all(self.current_frame)

    def clear_boxes(self) -> None:
        self.tracker.clear()
        self.view.set_objects(self.tracker.objects)
        self._update_tracking_status()

    # -- status / misc -----------------------------------------------------------------

    def _update_time_label(self, index: int) -> None:
        if self.source is None:
            return
        cur = index / self.source.fps
        total = self.source.frame_count / self.source.fps
        self.time_label.setText(f"{_fmt(cur)} / {_fmt(total)}")

    def _update_tracking_status(self) -> None:
        parts = [getattr(self, "_file_info", "")]
        active, lost = self.tracker.active_count, self.tracker.lost_count
        if active:
            parts.append(f"TRACKING {active} object{'s' if active != 1 else ''}")
        if lost:
            parts.append(f"{lost} LOST (click to reacquire)")
        self._set_status("  •  ".join(p for p in parts if p))

    def _set_status(self, text: str) -> None:
        self.status.showMessage(text)

    # -- drag & drop ---------------------------------------------------------------------

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls:
            self.load_path(urls[0].toLocalFile())

    def closeEvent(self, event) -> None:
        self._close_source()
        super().closeEvent(event)


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"
