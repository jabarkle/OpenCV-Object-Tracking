#!/usr/bin/env python3
"""Click-to-Track — classical CV object detection & tracking GUI.

Launch:  python app.py  [optional: path to an image or video]
"""

import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Click-to-Track")
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "ui" / "icon.png")))

    qss = Path(__file__).parent / "ui" / "style.qss"
    app.setStyleSheet(qss.read_text())

    window = MainWindow()
    window.show()

    if len(sys.argv) > 1:
        window.load_path(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
