"""High-performance virtualized QTableView for inspecting optimization results."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PyQt6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
)
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)


class PandasTableModel(QAbstractTableModel):
    """Fast read-only Qt model backed by a pandas DataFrame."""

    def __init__(self, df: pd.DataFrame | None = None, objective: str = "minimize", parent=None) -> None:
        super().__init__(parent)
        self._df = df.copy() if df is not None else pd.DataFrame()
        self._objective = objective
        self._best_row_idx: int | None = None
        self._compute_best_row()

    def set_dataframe(self, df: pd.DataFrame, objective: str = "minimize") -> None:
        self.beginResetModel()
        self._df = df.reset_index(drop=True).copy()
        self._objective = objective
        self._compute_best_row()
        self.endResetModel()

    def dataframe(self) -> pd.DataFrame:
        return self._df

    def _compute_best_row(self) -> None:
        self._best_row_idx = None
        if self._df.empty or "fit" not in self._df.columns:
            return
        subset = self._df
        if "valid" in subset.columns:
            valid_sub = subset[subset["valid"] == True]  # noqa: E712
            if not valid_sub.empty:
                subset = valid_sub
        if subset.empty:
            return
        try:
            idx = subset["fit"].idxmax() if self._objective == "maximize" else subset["fit"].idxmin()
            self._best_row_idx = int(idx)
        except Exception:
            self._best_row_idx = None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df.columns)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return str(self._df.columns[section])
        return str(section + 1)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None

        row = index.row()
        col = index.column()
        val = self._df.iat[row, col]

        if role == Qt.ItemDataRole.DisplayRole:
            if isinstance(val, (float, np.floating)):
                if np.isinf(val):
                    return "∞"
                if np.isnan(val):
                    return "—"
                return f"{val:.6g}"
            if isinstance(val, (bool, np.bool_)):
                return "Válido" if bool(val) else "Penalizado"
            return str(val)

        if role == Qt.ItemDataRole.UserRole:
            return val

        if role == Qt.ItemDataRole.TextAlignmentRole:
            if isinstance(val, (int, float, np.number)):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignCenter)

        if role == Qt.ItemDataRole.BackgroundRole:
            if self._best_row_idx is not None and row == self._best_row_idx:
                return QBrush(QColor(16, 185, 129, 55))
            if "valid" in self._df.columns and not bool(self._df.iloc[row]["valid"]):
                return QBrush(QColor(239, 68, 68, 38))

        return None


class ResultsFilterProxyModel(QSortFilterProxyModel):
    """Numeric-aware sorting and generation/validity filtering for results table."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._validity_mode = "all"  # "all", "valid", "penalized"
        self._min_gen: int | None = None
        self._max_gen: int | None = None

    def set_filters(self, validity_mode: str, min_gen: int | None, max_gen: int | None) -> None:
        self._validity_mode = validity_mode
        self._min_gen = min_gen
        self._max_gen = max_gen
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        model: PandasTableModel = self.sourceModel()  # type: ignore[assignment]
        df = model.dataframe()
        if df.empty:
            return False

        if self._validity_mode != "all" and "valid" in df.columns:
            is_valid = bool(df.iloc[source_row]["valid"])
            if self._validity_mode == "valid" and not is_valid:
                return False
            if self._validity_mode == "penalized" and is_valid:
                return False

        if "gen" in df.columns:
            gen_val = df.iloc[source_row]["gen"]
            if self._min_gen is not None and gen_val < self._min_gen:
                return False
            if self._max_gen is not None and gen_val > self._max_gen:
                return False

        return True

    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:
        lv = self.sourceModel().data(left, Qt.ItemDataRole.UserRole)
        rv = self.sourceModel().data(right, Qt.ItemDataRole.UserRole)
        try:
            return float(lv) < float(rv)
        except (TypeError, ValueError):
            return str(lv) < str(rv)


class ResultsTableWidget(QWidget):
    """Complete filterable, sortable table view for optimization individuals."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Filter bar
        bar = QHBoxLayout()
        bar.setSpacing(10)

        bar.addWidget(QLabel("Filtro:"))
        self.validity_combo = QComboBox()
        self.validity_combo.addItem("Todos os Indivíduos", "all")
        self.validity_combo.addItem("Apenas Válidos", "valid")
        self.validity_combo.addItem("Apenas Penalizados", "penalized")
        self.validity_combo.currentIndexChanged.connect(self._apply_filters)
        bar.addWidget(self.validity_combo)

        bar.addWidget(QLabel("Geração:"))
        self.min_gen_spin = QSpinBox()
        self.min_gen_spin.setRange(0, 100000)
        self.min_gen_spin.setPrefix("De ")
        self.min_gen_spin.valueChanged.connect(self._apply_filters)

        self.max_gen_spin = QSpinBox()
        self.max_gen_spin.setRange(0, 100000)
        self.max_gen_spin.setPrefix("Até ")
        self.max_gen_spin.valueChanged.connect(self._apply_filters)

        bar.addWidget(self.min_gen_spin)
        bar.addWidget(self.max_gen_spin)
        bar.addStretch(1)

        self.row_info_label = QLabel("0 registros")
        self.row_info_label.setProperty("role", "muted")
        bar.addWidget(self.row_info_label)
        layout.addLayout(bar)

        # Model + Proxy + View
        self.model = PandasTableModel(parent=self)
        self.proxy = ResultsFilterProxyModel(parent=self)
        self.proxy.setSourceModel(self.model)

        self.view = QTableView()
        self.view.setModel(self.proxy)
        self.view.setSortingEnabled(True)
        self.view.setAlternatingRowColors(True)
        self.view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.view.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.view)

    def set_dataframe(self, df: pd.DataFrame, objective: str = "minimize") -> None:
        self.model.set_dataframe(df, objective=objective)
        if not df.empty and "gen" in df.columns:
            min_g = int(df["gen"].min())
            max_g = int(df["gen"].max())
            self.min_gen_spin.blockSignals(True)
            self.max_gen_spin.blockSignals(True)
            self.min_gen_spin.setRange(min_g, max_g)
            self.max_gen_spin.setRange(min_g, max_g)
            self.min_gen_spin.setValue(min_g)
            self.max_gen_spin.setValue(max_g)
            self.min_gen_spin.blockSignals(False)
            self.max_gen_spin.blockSignals(False)
        self._apply_filters()
        self.view.resizeColumnsToContents()

    def _apply_filters(self) -> None:
        validity = self.validity_combo.currentData() or "all"
        df = self.model.dataframe()
        if "gen" in df.columns and not df.empty:
            min_g = self.min_gen_spin.value()
            max_g = self.max_gen_spin.value()
        else:
            min_g = None
            max_g = None
        self.proxy.set_filters(validity, min_g, max_g)
        total = self.model.rowCount()
        shown = self.proxy.rowCount()
        self.row_info_label.setText(f"Exibindo {shown} de {total} indivíduos")
