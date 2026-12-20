"""Interactive editor table for design variables, types (float/int), and bounds."""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

# Built-in presets tailored for Equipe Albatroz AeroDesign + classic benchmarks
VARIABLE_PRESETS: dict[str, list[tuple[str, str, float | int, float | int]]] = {
    "Benchmark 4D ([-5.12, 5.12])": [
        ("x1", "float", -5.12, 5.12),
        ("x2", "float", -5.12, 5.12),
        ("x3", "float", -5.12, 5.12),
        ("x4", "float", -5.12, 5.12),
    ],
    "Benchmark 2D ([-5.12, 5.12])": [
        ("x1", "float", -5.12, 5.12),
        ("x2", "float", -5.12, 5.12),
    ],
    "Benchmark 10D ([-5.12, 5.12])": [
        (f"x{i + 1}", "float", -5.12, 5.12) for i in range(10)
    ],
    "Aero Wing Demo (5 vars)": [
        ("span_b", "float", 1.2, 2.4),
        ("c_root", "float", 0.20, 0.45),
        ("taper_ratio", "float", 0.40, 1.00),
        ("incidence_iw", "float", 0.0, 6.0),
        ("airfoil_idx", "int", 0, 4),
    ],
    "Albatroz Micro (13 vars)": [
        ("c1", "float", 0.15, 0.45),
        ("chord_ratio2", "float", 0.4, 1.0),
        ("b1", "float", 0.5, 1.8),
        ("span_ratio2", "float", 0.2, 0.8),
        ("iw", "float", 0.0, 5.0),
        ("nperfilw1", "int", 0, 10),
        ("nperfilw2", "int", 0, 10),
        ("zwGround", "float", 0.1, 0.4),
        ("xCG", "float", 0.15, 0.45),
        ("vh", "float", 0.3, 0.9),
        ("ih", "float", -4.0, 2.0),
        ("nperfilh", "int", 0, 5),
        ("motorindex", "int", 0, 8),
    ],
    "Albatroz Regular (20 vars)": [
        ("b1", "float", 0.6, 2.0),
        ("span_ratio_2", "float", 0.2, 0.8),
        ("span_ratio_b3", "float", 0.1, 0.6),
        ("c1", "float", 0.2, 0.6),
        ("chord_ratio_c2", "float", 0.4, 1.0),
        ("chord_ratio_c3", "float", 0.3, 1.0),
        ("nperfilw1", "int", 0, 12),
        ("nperfilw2", "int", 0, 12),
        ("nperfilw3", "int", 0, 12),
        ("iw", "float", 0.0, 5.0),
        ("zwground", "float", 0.15, 0.5),
        ("xCG", "float", 0.2, 0.5),
        ("Vh", "float", 0.3, 1.0),
        ("ARh", "float", 2.5, 6.0),
        ("nperfilh", "int", 0, 6),
        ("lt", "float", 0.5, 1.5),
        ("it", "float", -5.0, 2.0),
        ("xTDP", "float", 0.05, 0.35),
        ("AtivaProfundor", "int", 0, 1),
        ("motorIndex", "int", 0, 10),
    ],
}


class VariablesTableWidget(QWidget):
    """Editable grid for optimization variables with presets and CSV/Excel import."""

    variables_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)

        preset_lbl = QLabel("Preset:")
        preset_lbl.setProperty("role", "muted")
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(VARIABLE_PRESETS.keys()))

        self.apply_preset_btn = QPushButton("Aplicar")
        self.apply_preset_btn.clicked.connect(self._on_apply_preset)

        self.add_btn = QPushButton("+ Variável")
        self.add_btn.setProperty("variant", "primary")
        self.add_btn.clicked.connect(self.add_row)

        self.remove_btn = QPushButton("- Remover")
        self.remove_btn.clicked.connect(self.remove_selected_rows)

        self.import_btn = QPushButton("Importar CSV/XLSX")
        self.import_btn.clicked.connect(self._import_bounds)

        self.count_label = QLabel("0 variáveis")
        self.count_label.setProperty("role", "muted")

        toolbar.addWidget(preset_lbl)
        toolbar.addWidget(self.preset_combo, 1)
        toolbar.addWidget(self.apply_preset_btn)
        toolbar.addSpacing(8)
        toolbar.addWidget(self.add_btn)
        toolbar.addWidget(self.remove_btn)
        toolbar.addWidget(self.import_btn)
        toolbar.addStretch(1)
        toolbar.addWidget(self.count_label)
        layout.addLayout(toolbar)

        # Table
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Variável", "Tipo", "Limite Mín (lb)", "Limite Máx (ub)"])
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(210)
        layout.addWidget(self.table)

        # Default initial preset
        self.apply_preset("Benchmark 4D ([-5.12, 5.12])")

    def _update_count(self) -> None:
        n = self.table.rowCount()
        self.count_label.setText(f"{n} {'variável' if n == 1 else 'variáveis'}")

    def add_row(
        self,
        name: str | None = None,
        var_type: str = "float",
        lb: float | int = -5.0,
        ub: float | int = 5.0,
    ) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)

        var_name = name if isinstance(name, str) and name else f"x{row + 1}"
        self.table.setItem(row, 0, QTableWidgetItem(var_name))

        type_combo = QComboBox()
        type_combo.addItems(["float", "int"])
        type_combo.setCurrentText("int" if var_type == "int" else "float")
        self.table.setCellWidget(row, 1, type_combo)

        lb_item = QTableWidgetItem(str(lb))
        lb_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        ub_item = QTableWidgetItem(str(ub))
        ub_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.table.setItem(row, 2, lb_item)
        self.table.setItem(row, 3, ub_item)

        self._update_count()
        self.variables_changed.emit()

    def remove_selected_rows(self) -> None:
        selected = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not selected and self.table.rowCount() > 1:
            selected = [self.table.rowCount() - 1]
        for row in selected:
            if self.table.rowCount() > 1:
                self.table.removeRow(row)
        self._update_count()
        self.variables_changed.emit()

    def _on_apply_preset(self) -> None:
        self.apply_preset(self.preset_combo.currentText())

    def apply_preset(self, preset_name: str) -> None:
        rows = VARIABLE_PRESETS.get(preset_name)
        if not rows:
            return
        self.table.setRowCount(0)
        for name, vtype, lb, ub in rows:
            self.add_row(name, vtype, lb, ub)
        if self.preset_combo.findText(preset_name) >= 0:
            self.preset_combo.setCurrentText(preset_name)

    def set_variables(
        self,
        var_names: list[str],
        min_values: list,
        max_values: list,
        var_types: list[str] | None = None,
    ) -> None:
        self.table.setRowCount(0)
        for i, (name, lb, ub) in enumerate(zip(var_names, min_values, max_values)):
            if var_types and i < len(var_types):
                vtype = var_types[i]
            else:
                vtype = "int" if isinstance(lb, int) and isinstance(ub, int) else "float"
            self.add_row(name, vtype, lb, ub)

    def get_variables(self) -> tuple[list[str], list[float | int], list[float | int], list[str]]:
        """Parse and validate all rows; returns (var_names, min_values, max_values, var_types)."""
        names: list[str] = []
        mins: list[float | int] = []
        maxs: list[float | int] = []
        types: list[str] = []

        if self.table.rowCount() == 0:
            raise ValueError("Adicione pelo menos uma variável de projeto.")

        for row in range(self.table.rowCount()):
            name_item = self.table.item(row, 0)
            name = name_item.text().strip() if name_item else f"Var_{row + 1}"
            if not name:
                name = f"Var_{row + 1}"

            combo = self.table.cellWidget(row, 1)
            vtype = combo.currentText() if isinstance(combo, QComboBox) else "float"

            lb_txt = (self.table.item(row, 2).text().strip() if self.table.item(row, 2) else "").replace(",", ".")
            ub_txt = (self.table.item(row, 3).text().strip() if self.table.item(row, 3) else "").replace(",", ".")

            try:
                if vtype == "int":
                    lb_val: float | int = int(round(float(lb_txt)))
                    ub_val: float | int = int(round(float(ub_txt)))
                else:
                    lb_val = float(lb_txt)
                    ub_val = float(ub_txt)
            except ValueError as exc:
                raise ValueError(f"Limites inválidos na variável '{name}' (linha {row + 1}).") from exc

            if ub_val < lb_val:
                raise ValueError(
                    f"Limite máximo ({ub_val}) menor que o mínimo ({lb_val}) na variável '{name}'."
                )

            names.append(name)
            mins.append(lb_val)
            maxs.append(ub_val)
            types.append(vtype)

        return names, mins, maxs, types

    def _import_bounds(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Importar Variáveis e Limites",
            "",
            "Planilhas (*.csv *.xlsx *.xls)",
        )
        if not path:
            return
        try:
            df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
            cols_lower = {c.lower().strip(): c for c in df.columns}
            name_col = cols_lower.get("name") or cols_lower.get("variavel") or cols_lower.get("var") or df.columns[0]
            lb_col = cols_lower.get("lb") or cols_lower.get("min") or cols_lower.get("min_value") or df.columns[1]
            ub_col = cols_lower.get("ub") or cols_lower.get("max") or cols_lower.get("max_value") or df.columns[2]
            type_col = cols_lower.get("type") or cols_lower.get("tipo")

            self.table.setRowCount(0)
            for _, row in df.iterrows():
                vtype = str(row[type_col]).strip().lower() if type_col and pd.notna(row[type_col]) else "float"
                vtype = "int" if vtype.startswith("int") else "float"
                lb = int(row[lb_col]) if vtype == "int" else float(row[lb_col])
                ub = int(row[ub_col]) if vtype == "int" else float(row[ub_col])
                self.add_row(str(row[name_col]).strip(), vtype, lb, ub)
        except Exception as exc:
            QMessageBox.warning(self, "Erro ao Importar", f"Não foi possível importar o arquivo:\n{exc}")
