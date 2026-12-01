"""Threaded video-file reader emitting frames as Qt signals."""

from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class VideoSource(QThread):
    """Reads a video file on its own thread, paced to the source FPS.

    Signals:
        frame_ready(np.ndarray, int): BGR frame and its 0-based index.
        finished_playback(): the last frame was emitted.
    """

    frame_ready = Signal(np.ndarray, int)
    finished_playback = Signal()

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise IOError(f"Could not open video: {path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        if self.fps <= 1:
            self.fps = 30.0
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._playing = False
        self._stop = False
        self._seek_to: int | None = None

    # -- controls (called from the UI thread) --------------------------------

    def play(self) -> None:
        self._playing = True

    def pause(self) -> None:
        self._playing = False

    @property
    def playing(self) -> bool:
        return self._playing

    def seek(self, frame_index: int) -> None:
        self._seek_to = max(0, min(frame_index, self.frame_count - 1))

    def stop(self) -> None:
        self._stop = True
        self._playing = False
        self.wait(2000)

    # -- thread body ----------------------------------------------------------

    def run(self) -> None:
        interval = 1.0 / self.fps
        # Emit the first frame immediately so the user sees the video and can
        # click an object before pressing play.
        self._emit_next()
        while not self._stop:
            if self._seek_to is not None:
                target = self._seek_to
                self._seek_to = None
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                self._emit_next()
                continue
            if not self._playing:
                time.sleep(0.02)
                continue
            start = time.perf_counter()
            if not self._emit_next():
                self._playing = False
                self.finished_playback.emit()
                continue
            elapsed = time.perf_counter() - start
            if elapsed < interval:
                time.sleep(interval - elapsed)
        self._cap.release()

    def _emit_next(self) -> bool:
        index = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        ok, frame = self._cap.read()
        if not ok:
            return False
        self.frame_ready.emit(frame, index)
        return True
