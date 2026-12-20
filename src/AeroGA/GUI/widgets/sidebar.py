"""Modern Albatroz-branded left sidebar navigation widget."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from AeroGA import __version__
from AeroGA.GUI.theme import PALETTE
from AeroGA.Utilities.paths import get_resource_path


class SidebarWidget(QFrame):
    """Fixed navigation rail with Equipe Albatroz logo, page buttons, and live status."""

    page_selected = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("sidebar", True)
        self.setFixedWidth(236)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 18, 14, 16)
        layout.setSpacing(8)

        # Logo & Brand Header
        logo_box = QFrame()
        logo_box.setStyleSheet(
            f"background-color: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; border-radius: 10px;"
        )
        logo_layout = QVBoxLayout(logo_box)
        logo_layout.setContentsMargins(12, 12, 12, 10)
        logo_layout.setSpacing(6)

        self.logo_label = QLabel()
        self.logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.logo_label.setStyleSheet("background: transparent; border: none;")
        logo_path = get_resource_path("assets/White_Albatroz.png")
        if not logo_path.exists():
            logo_path = get_resource_path("White_Albatroz.png")
        if logo_path.exists():
            pixmap = QPixmap(str(logo_path))
            if not pixmap.isNull():
                scaled = pixmap.scaledToWidth(182, Qt.TransformationMode.SmoothTransformation)
                self.logo_label.setPixmap(scaled)
        else:
            self.logo_label.setText("ALBATROZ")
            self.logo_label.setStyleSheet("font-size: 18px; font-weight: 800; color: #FFFFFF; border: none;")

        title_lbl = QLabel("AeroGA")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #FFFFFF; background: transparent; border: none;"
        )
        sub_lbl = QLabel("Equipe Albatroz AeroDesign")
        sub_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub_lbl.setStyleSheet(
            f"font-size: 11px; color: {PALETTE['accent']}; background: transparent; border: none;"
        )

        logo_layout.addWidget(self.logo_label)
        logo_layout.addWidget(title_lbl)
        logo_layout.addWidget(sub_lbl)
        layout.addWidget(logo_box)

        nav_header = QLabel("NAVEGAÇÃO")
        nav_header.setStyleSheet(
            f"font-size: 10px; font-weight: 700; letter-spacing: 1px; "
            f"color: {PALETTE['text_muted']}; padding: 10px 6px 2px 6px; background: transparent;"
        )
        layout.addWidget(nav_header)

        self._nav_buttons: list[QPushButton] = []
        nav_items = [
            ("⚙   Configuração", 0),
            ("📈   Monitoramento", 1),
            ("📊   Resultados", 2),
            ("📖   Manual", 3),
        ]
        for label, idx in nav_items:
            btn = QPushButton(label)
            btn.setProperty("nav", True)
            btn.setProperty("active", idx == 0)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, i=idx: self._on_nav_clicked(i))
            self._nav_buttons.append(btn)
            layout.addWidget(btn)

        layout.addStretch(1)

        # Live Status Mini-Card
        self.status_card = QFrame()
        self.status_card.setProperty("card", True)
        status_layout = QVBoxLayout(self.status_card)
        status_layout.setContentsMargins(12, 10, 12, 10)
        status_layout.setSpacing(6)

        status_title = QLabel("STATUS DO MOTOR")
        status_title.setStyleSheet(
            f"font-size: 10px; font-weight: 700; letter-spacing: 0.8px; "
            f"color: {PALETTE['text_muted']}; background: transparent;"
        )
        self.status_badge = QLabel("● Pronto")
        self.status_badge.setStyleSheet(
            f"font-size: 12px; font-weight: 700; color: {PALETTE['success']}; background: transparent;"
        )
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(14)

        status_layout.addWidget(status_title)
        status_layout.addWidget(self.status_badge)
        status_layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_card)

        version_lbl = QLabel(f"AeroGA v{__version__}")
        version_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        version_lbl.setStyleSheet(
            f"font-size: 10px; color: {PALETTE['text_muted']}; padding-top: 4px; background: transparent;"
        )
        layout.addWidget(version_lbl)

    def _on_nav_clicked(self, index: int) -> None:
        self.set_active_page(index)
        self.page_selected.emit(index)

    def set_active_page(self, index: int) -> None:
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def set_status(self, text: str, state: str = "idle", progress: int | None = None) -> None:
        """Update status badge color/text and optional progress percentage (0-100)."""
        color_map = {
            "idle": PALETTE["text_secondary"],
            "running": PALETTE["accent"],
            "paused": PALETTE["warning"],
            "done": PALETTE["success"],
            "error": PALETTE["danger"],
        }
        color = color_map.get(state, PALETTE["text_secondary"])
        self.status_badge.setText(f"● {text}")
        self.status_badge.setStyleSheet(
            f"font-size: 12px; font-weight: 700; color: {color}; background: transparent;"
        )
        if progress is not None:
            self.progress_bar.setValue(max(0, min(100, int(progress))))
