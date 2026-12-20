"""Albatroz Aero-Dark visual identity, QSS stylesheet, and PyQtGraph theming."""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtGui import QFont

# Albatroz Aero-Dark Color Palette
PALETTE = {
    "bg_dark": "#0B1220",
    "bg_sidebar": "#0E1729",
    "bg_card": "#111C30",
    "bg_card_alt": "#15233B",
    "bg_input": "#0A1324",
    "bg_plot_dark": "#0D1628",
    "border": "#1E3050",
    "border_light": "#2A426B",
    "primary": "#4D83A3",       # Equipe Albatroz steel blue
    "primary_hover": "#5D97B9",
    "accent": "#38BDF8",        # Aviation sky cyan
    "success": "#10B981",       # Emerald (Best Fitness)
    "warning": "#F59E0B",       # Amber (Average Fitness)
    "purple": "#A78BFA",        # Violet (Diversity)
    "danger": "#EF4444",        # Red (Stop / Penalized)
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}


def configure_pyqtgraph() -> None:
    """Apply global PyQtGraph visual settings for crisp antialiased charts."""
    pg.setConfigOptions(
        antialias=True,
        background=PALETTE["bg_plot_dark"],
        foreground=PALETTE["text_primary"],
        useOpenGL=False,
    )


def style_plot_widget(
    plot_widget: pg.PlotWidget,
    title: str = "",
    left_label: str = "",
    bottom_label: str = "",
    light_mode: bool = False,
) -> None:
    """Apply consistent Aero-Dark or Report-Light styling to a PyQtGraph PlotWidget."""
    bg = "#FFFFFF" if light_mode else PALETTE["bg_plot_dark"]
    fg = "#0F172A" if light_mode else PALETTE["text_primary"]
    axis_color = "#334155" if light_mode else "#3B5278"
    grid_alpha = 0.25 if light_mode else 0.20

    plot_widget.setBackground(bg)
    plot_item = plot_widget.getPlotItem()
    plot_item.showGrid(x=True, y=True, alpha=grid_alpha)

    if title:
        plot_item.setTitle(title, color=fg, size="11pt")
    else:
        plot_item.setTitle(None)

    label_style = {"color": fg, "font-size": "10pt"}
    if left_label:
        plot_item.setLabel("left", left_label, **label_style)
    if bottom_label:
        plot_item.setLabel("bottom", bottom_label, **label_style)

    tick_font = QFont("Segoe UI", 9)
    for axis_name in ("left", "bottom", "top", "right"):
        axis = plot_item.getAxis(axis_name)
        if axis is not None:
            axis.setPen(pg.mkPen(color=axis_color, width=1))
            axis.setTextPen(pg.mkPen(color=fg))
            axis.setStyle(tickFont=tick_font)


def get_app_stylesheet() -> str:
    """Return the complete QSS stylesheet for the AeroGA Hub."""
    p = PALETTE
    return f"""
    QMainWindow, QWidget {{
        background-color: {p['bg_dark']};
        color: {p['text_primary']};
        font-family: "Segoe UI", "Inter", Arial, sans-serif;
        font-size: 13px;
    }}

    /* Scroll Areas */
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical {{
        background: {p['bg_dark']};
        width: 9px;
        margin: 0px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['border_light']};
        min-height: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p['primary']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: {p['bg_dark']};
        height: 9px;
        margin: 0px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p['border_light']};
        min-width: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {p['primary']};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}

    /* Cards & Group Containers */
    QFrame[card="true"] {{
        background-color: {p['bg_card']};
        border: 1px solid {p['border']};
        border-radius: 10px;
    }}
    QFrame[sidebar="true"] {{
        background-color: {p['bg_sidebar']};
        border-right: 1px solid {p['border']};
    }}
    QFrame[kpi="true"] {{
        background-color: {p['bg_card']};
        border: 1px solid {p['border']};
        border-radius: 10px;
    }}

    QLabel[role="page_title"] {{
        font-size: 20px;
        font-weight: 700;
        color: {p['text_primary']};
        background: transparent;
    }}
    QLabel[role="page_subtitle"] {{
        font-size: 12px;
        color: {p['text_secondary']};
        background: transparent;
    }}
    QLabel[role="section_title"] {{
        font-size: 14px;
        font-weight: 600;
        color: {p['accent']};
        background: transparent;
    }}
    QLabel[role="muted"] {{
        color: {p['text_secondary']};
        font-size: 12px;
        background: transparent;
    }}

    /* Inputs */
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
        background-color: {p['bg_input']};
        color: {p['text_primary']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 5px 8px;
        selection-background-color: {p['primary']};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
        border: 1px solid {p['accent']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p['bg_card']};
        color: {p['text_primary']};
        border: 1px solid {p['border_light']};
        selection-background-color: {p['primary']};
    }}

    /* Checkboxes */
    QCheckBox {{
        spacing: 8px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {p['border_light']};
        background: {p['bg_input']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {p['accent']};
        border-color: {p['accent']};
    }}

    /* Buttons */
    QPushButton {{
        background-color: {p['bg_card_alt']};
        color: {p['text_primary']};
        border: 1px solid {p['border_light']};
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: #1D3152;
        border-color: {p['accent']};
    }}
    QPushButton:pressed {{
        background-color: #162640;
    }}
    QPushButton:disabled {{
        background-color: #0F172A;
        color: {p['text_muted']};
        border-color: {p['border']};
    }}
    QPushButton[variant="primary"] {{
        background-color: {p['primary']};
        border: 1px solid #5F9AB9;
        color: #FFFFFF;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {p['primary_hover']};
        border-color: {p['accent']};
    }}
    QPushButton[variant="success"] {{
        background-color: #059669;
        border: 1px solid {p['success']};
        color: #FFFFFF;
    }}
    QPushButton[variant="success"]:hover {{
        background-color: {p['success']};
    }}
    QPushButton[variant="warning"] {{
        background-color: #B45309;
        border: 1px solid {p['warning']};
        color: #FFFFFF;
    }}
    QPushButton[variant="warning"]:hover {{
        background-color: #D97706;
    }}
    QPushButton[variant="danger"] {{
        background-color: #B91C1C;
        border: 1px solid {p['danger']};
        color: #FFFFFF;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: {p['danger']};
    }}

    /* Sidebar Navigation Buttons */
    QPushButton[nav="true"] {{
        text-align: left;
        padding: 11px 16px;
        border: none;
        border-left: 3px solid transparent;
        border-radius: 6px;
        background-color: transparent;
        color: {p['text_secondary']};
        font-size: 13px;
        font-weight: 600;
    }}
    QPushButton[nav="true"]:hover {{
        background-color: {p['bg_card']};
        color: {p['text_primary']};
    }}
    QPushButton[nav="true"][active="true"] {{
        background-color: #162642;
        color: #FFFFFF;
        border-left: 3px solid {p['accent']};
    }}

    /* Tabs */
    QTabWidget::pane {{
        border: 1px solid {p['border']};
        border-radius: 8px;
        background-color: {p['bg_card']};
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {p['bg_sidebar']};
        color: {p['text_secondary']};
        padding: 8px 18px;
        margin-right: 4px;
        border: 1px solid {p['border']};
        border-bottom: none;
        border-top-left-radius: 7px;
        border-top-right-radius: 7px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        background-color: {p['bg_card']};
        color: {p['accent']};
        border-color: {p['border_light']};
    }}
    QTabBar::tab:hover:!selected {{
        color: {p['text_primary']};
    }}

    /* Tables */
    QTableView, QTableWidget {{
        background-color: {p['bg_input']};
        alternate-background-color: #0E182B;
        gridline-color: {p['border']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        selection-background-color: #1E3A5F;
        selection-color: #FFFFFF;
    }}
    QHeaderView::section {{
        background-color: {p['bg_card_alt']};
        color: {p['text_primary']};
        padding: 6px 8px;
        border: none;
        border-right: 1px solid {p['border']};
        border-bottom: 1px solid {p['border']};
        font-weight: 600;
    }}

    /* Progress Bar */
    QProgressBar {{
        background-color: {p['bg_input']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        text-align: center;
        color: #FFFFFF;
        font-weight: 600;
        min-height: 16px;
    }}
    QProgressBar::chunk {{
        background-color: qlineargradient(
            x1:0, y1:0, x2:1, y2:0,
            stop:0 {p['primary']}, stop:1 {p['accent']}
        );
        border-radius: 5px;
    }}

    /* Sliders */
    QSlider::groove:horizontal {{
        height: 6px;
        background: {p['bg_input']};
        border: 1px solid {p['border']};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {p['accent']};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QSlider::sub-page:horizontal {{
        background: {p['primary']};
        border-radius: 3px;
    }}

    /* List Widgets */
    QListWidget {{
        background-color: {p['bg_input']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 4px;
    }}
    QListWidget::item:selected {{
        background-color: {p['primary']};
        color: #FFFFFF;
        border-radius: 4px;
    }}

    /* Tooltips */
    QToolTip {{
        background-color: {p['bg_card_alt']};
        color: {p['text_primary']};
        border: 1px solid {p['accent']};
        padding: 4px 8px;
        border-radius: 4px;
    }}
    """
