"""Application bootstrap for AeroGA Optimization Hub."""

from __future__ import annotations

import multiprocessing
import sys

from PyQt6.QtWidgets import QApplication

from AeroGA.GUI.main_window import MainWindow
from AeroGA.GUI.theme import configure_pyqtgraph, get_app_stylesheet


def create_app(argv: list[str] | None = None) -> tuple[QApplication, MainWindow]:
    """Instantiate QApplication and MainWindow with Albatroz Aero-Dark styling."""
    configure_pyqtgraph()
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("AeroGA Optimization Hub")
    app.setOrganizationName("Equipe Albatroz AeroDesign")
    app.setStyleSheet(get_app_stylesheet())

    window = MainWindow()
    return app, window


def main() -> int:
    """Launch the AeroGA PyQt6 desktop hub."""
    multiprocessing.freeze_support()
    app, window = create_app(sys.argv)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
