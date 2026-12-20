"""High-resolution PNG, JPG, and SVG exporters with optional white-background Report Mode."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pyqtgraph as pg
import pyqtgraph.exporters as pg_exporters
from PyQt6.QtCore import QRectF, QSize
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QApplication, QWidget


def _resolve_export_item(widget: pg.PlotWidget | pg.GraphicsLayoutWidget):
    """Return the root GraphicsItem suitable for PyQtGraph ImageExporter."""
    if isinstance(widget, pg.GraphicsLayoutWidget):
        return widget.ci
    if isinstance(widget, pg.PlotWidget):
        return widget.getPlotItem()
    return widget.scene()


def _export_svg_native(widget: pg.PlotWidget | pg.GraphicsLayoutWidget, target: Path, light_mode: bool) -> None:
    """Render the PyQtGraph scene directly to a clean vector SVG via Qt6 QSvgGenerator."""
    from PyQt6.QtSvg import QSvgGenerator

    rect = widget.rect()
    w = max(800, rect.width())
    h = max(500, rect.height())

    generator = QSvgGenerator()
    generator.setFileName(str(target))
    generator.setSize(QSize(w, h))
    generator.setViewBox(QRectF(0, 0, w, h))
    generator.setTitle("AeroGA Chart — Equipe Albatroz")

    painter = QPainter()
    painter.begin(generator)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bg = QColor("#FFFFFF") if light_mode else QColor("#0D1628")
        painter.fillRect(QRectF(0, 0, w, h), bg)
        widget.scene().render(painter, QRectF(0, 0, w, h))
    finally:
        painter.end()


def export_graphics_scene(
    widget: pg.PlotWidget | pg.GraphicsLayoutWidget,
    file_path: str | Path,
    *,
    width: int = 1600,
    rerender_fn: Callable[[bool], None] | None = None,
    light_mode: bool = False,
) -> Path:
    """Export a PyQtGraph PlotWidget or GraphicsLayoutWidget to PNG, JPG, or SVG.

    If ``rerender_fn`` is provided and ``light_mode=True``, temporarily re-renders
    the chart in white-background Report Mode, exports it, and restores the dark UI.
    """
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()

    try:
        if rerender_fn is not None and light_mode:
            rerender_fn(True)
            QApplication.processEvents()

        if suffix == ".svg":
            _export_svg_native(widget, target, light_mode=light_mode)
        else:
            item = _resolve_export_item(widget)
            exporter = pg_exporters.ImageExporter(item)
            if width > 0:
                exporter.parameters()["width"] = int(width)
            exporter.export(str(target))
    finally:
        if rerender_fn is not None and light_mode:
            rerender_fn(False)
            QApplication.processEvents()

    return target


def export_widget_snapshot(widget: QWidget, file_path: str | Path) -> Path:
    """Capture any Qt container widget (such as the full live telemetry dashboard) as PNG/JPG."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pixmap = widget.grab()
    fmt = "JPG" if target.suffix.lower() in (".jpg", ".jpeg") else "PNG"
    pixmap.save(str(target), fmt)
    return target
