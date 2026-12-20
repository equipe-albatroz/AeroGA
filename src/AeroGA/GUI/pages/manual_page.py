"""Page 4 — Integrated User Manual viewer rendering README.md (PyInstaller-safe)."""

from __future__ import annotations

from PyQt6.QtGui import QTextCursor, QTextDocument
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from AeroGA.GUI.theme import PALETTE
from AeroGA.Utilities.paths import get_resource_path

_MARKDOWN_CSS = f"""
body {{
    color: {PALETTE['text_primary']};
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 14px;
    line-height: 1.55;
}}
h1 {{
    color: #FFFFFF;
    font-size: 24px;
    margin-top: 8px;
    margin-bottom: 12px;
    border-bottom: 1px solid {PALETTE['border_light']};
    padding-bottom: 6px;
}}
h2 {{
    color: {PALETTE['accent']};
    font-size: 18px;
    margin-top: 20px;
    margin-bottom: 8px;
}}
h3 {{
    color: #7DD3FC;
    font-size: 15px;
    margin-top: 14px;
    margin-bottom: 6px;
}}
a {{
    color: {PALETTE['accent']};
    text-decoration: none;
}}
code {{
    font-family: "Cascadia Code", "Consolas", monospace;
    background-color: {PALETTE['bg_input']};
    color: #7DD3FC;
    padding: 1px 4px;
}}
pre {{
    font-family: "Cascadia Code", "Consolas", monospace;
    background-color: {PALETTE['bg_input']};
    color: #E2E8F0;
    padding: 10px 12px;
    border: 1px solid {PALETTE['border']};
}}
table {{
    border-collapse: collapse;
    margin: 10px 0;
}}
th {{
    background-color: {PALETTE['bg_card_alt']};
    color: #FFFFFF;
    padding: 6px 10px;
    border: 1px solid {PALETTE['border_light']};
}}
td {{
    padding: 6px 10px;
    border: 1px solid {PALETTE['border']};
}}
hr {{
    border: none;
    border-top: 1px solid {PALETTE['border']};
    margin: 14px 0;
}}
"""


class ManualPage(QWidget):
    """Renders README.md inside the AeroGA Hub with search and font zoom controls."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._font_size = 13

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Manual do Usuário")
        title.setProperty("role", "page_title")
        self.source_label = QLabel("Documentação completa do AeroGA Hub (README.md)")
        self.source_label.setProperty("role", "page_subtitle")
        title_box.addWidget(title)
        title_box.addWidget(self.source_label)
        hdr.addLayout(title_box, 1)

        # Search & Zoom Toolbar
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Buscar no manual...")
        self.search_input.setFixedWidth(230)
        self.search_input.returnPressed.connect(lambda: self.find_text(backward=False))

        self.prev_btn = QPushButton("◀")
        self.prev_btn.setToolTip("Ocorrência anterior")
        self.prev_btn.setFixedWidth(36)
        self.prev_btn.clicked.connect(lambda: self.find_text(backward=True))

        self.next_btn = QPushButton("▶")
        self.next_btn.setToolTip("Próxima ocorrência")
        self.next_btn.setFixedWidth(36)
        self.next_btn.clicked.connect(lambda: self.find_text(backward=False))

        self.zoom_out_btn = QPushButton("A-")
        self.zoom_out_btn.setToolTip("Diminuir fonte")
        self.zoom_out_btn.setFixedWidth(40)
        self.zoom_out_btn.clicked.connect(lambda: self._adjust_font(-1))

        self.zoom_in_btn = QPushButton("A+")
        self.zoom_in_btn.setToolTip("Aumentar fonte")
        self.zoom_in_btn.setFixedWidth(40)
        self.zoom_in_btn.clicked.connect(lambda: self._adjust_font(1))

        self.reload_btn = QPushButton("↻ Recarregar")
        self.reload_btn.clicked.connect(self.load_readme)

        hdr.addWidget(self.search_input)
        hdr.addWidget(self.prev_btn)
        hdr.addWidget(self.next_btn)
        hdr.addSpacing(8)
        hdr.addWidget(self.zoom_out_btn)
        hdr.addWidget(self.zoom_in_btn)
        hdr.addWidget(self.reload_btn)
        layout.addLayout(hdr)

        # Reader Card
        card = QFrame()
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 14, 16, 14)

        self.viewer = QTextBrowser()
        self.viewer.setOpenExternalLinks(True)
        self.viewer.setReadOnly(True)
        self.viewer.setStyleSheet(
            f"QTextBrowser {{ background-color: {PALETTE['bg_card']}; border: none; padding: 6px; }}"
        )
        self.viewer.document().setDefaultStyleSheet(_MARKDOWN_CSS)
        card_layout.addWidget(self.viewer)
        layout.addWidget(card, 1)

        self.load_readme()

    def load_readme(self) -> None:
        readme_path = get_resource_path("README.md")
        if readme_path.exists():
            content = readme_path.read_text(encoding="utf-8")
            self.viewer.setMarkdown(content)
            self.source_label.setText(f"Fonte: {readme_path.name}")
        else:
            self.viewer.setMarkdown(
                "# Manual Indisponível\n\nNão foi possível localizar o arquivo `README.md`."
            )
            self.source_label.setText("README.md não encontrado")
        self._apply_font_size()

    def find_text(self, backward: bool = False) -> bool:
        query = self.search_input.text().strip()
        if not query:
            return False

        flags = QTextDocument.FindFlag.FindBackward if backward else QTextDocument.FindFlag(0)
        found = self.viewer.find(query, flags)
        if not found:
            # Wrap around from start/end of document
            cursor = self.viewer.textCursor()
            move_op = QTextCursor.MoveOperation.End if backward else QTextCursor.MoveOperation.Start
            cursor.movePosition(move_op)
            self.viewer.setTextCursor(cursor)
            found = self.viewer.find(query, flags)
        return found

    def _adjust_font(self, delta: int) -> None:
        self._font_size = max(10, min(22, self._font_size + delta))
        self._apply_font_size()

    def _apply_font_size(self) -> None:
        font = self.viewer.font()
        font.setPointSize(self._font_size)
        self.viewer.setFont(font)
