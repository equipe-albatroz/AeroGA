"""Reusable cockpit-style KPI telemetry card widget."""

from __future__ import annotations

from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from AeroGA.GUI.theme import PALETTE


class KpiCard(QFrame):
    """Compact metric card with colored top accent, title, value, and subtitle."""

    def __init__(
        self,
        title: str,
        initial_value: str = "—",
        subtitle: str = "",
        accent_color: str = PALETTE["accent"],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("kpi", True)
        self.setStyleSheet(
            f"QFrame[kpi='true'] {{"
            f"  background-color: {PALETTE['bg_card']};"
            f"  border: 1px solid {PALETTE['border']};"
            f"  border-top: 3px solid {accent_color};"
            f"  border-radius: 10px;"
            f"}}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(3)

        self.title_label = QLabel(title.upper())
        self.title_label.setStyleSheet(
            f"font-size: 10px; font-weight: 700; letter-spacing: 0.7px; "
            f"color: {PALETTE['text_secondary']}; background: transparent;"
        )

        self.value_label = QLabel(initial_value)
        self.value_label.setStyleSheet(
            f"font-size: 20px; font-weight: 700; color: {PALETTE['text_primary']}; background: transparent;"
        )

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setStyleSheet(
            f"font-size: 11px; color: {accent_color}; background: transparent;"
        )

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)

    def set_metric(self, value: str, subtitle: str | None = None) -> None:
        self.value_label.setText(value)
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)
