"""Page 3 — Post-Optimization Results Table, Interactive PyQtGraph Studio, Sensitivity, and Exporters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from AeroGA.GUI.plots.analysis_plots import (
    render_boxplot,
    render_histogram,
    render_parallel_coordinates,
    render_scatter,
    render_sensitivity,
)
from AeroGA.GUI.plots.exporters import export_graphics_scene
from AeroGA.GUI.theme import PALETTE
from AeroGA.GUI.widgets.results_table import ResultsTableWidget
from AeroGA.GUI.worker import OptimizationConfig, SensitivityWorker
from AeroGA.Utilities.paths import get_output_dir
from AeroGA.Utilities.PostProcessing import (
    export_results,
    load_results_file,
    out_to_dataframe,
)


class ResultsPage(QWidget):
    """Post-processing lab: filterable table + PyQtGraph chart studio + exports + sensitivity."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._out: dict | None = None
        self._config: OptimizationConfig | None = None
        self._df: pd.DataFrame = pd.DataFrame()
        self._sens_df: pd.DataFrame = pd.DataFrame()
        self._var_cols: list[str] = []
        self._all_numeric_cols: list[str] = []
        self._min_values: list | None = None
        self._max_values: list | None = None
        self._objective: str = "minimize"
        self._best_row: pd.Series | None = None
        self._sens_worker: SensitivityWorker | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(12)

        # Header & Export Toolbar
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Resultados")
        title.setProperty("role", "page_title")
        subtitle = QLabel("Explore todos os indivíduos em tabela, gere gráficos interativos e exporte dados ou figuras.")
        subtitle.setProperty("role", "page_subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        hdr.addLayout(title_box, 1)

        self.import_btn = QPushButton("📂 Importar XLSX/CSV")
        self.import_btn.clicked.connect(self.import_external_results)

        self.export_data_btn = QPushButton("💾 Exportar Dados")
        self.export_data_btn.setProperty("variant", "primary")
        self.export_data_btn.clicked.connect(self.export_data_dialog)

        hdr.addWidget(self.import_btn)
        hdr.addWidget(self.export_data_btn)
        layout.addLayout(hdr)

        # Best Individual Highlight Banner
        self.best_banner = QFrame()
        self.best_banner.setStyleSheet(
            f"QFrame {{ background-color: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; "
            f"border-left: 4px solid {PALETTE['success']}; border-radius: 8px; }}"
        )
        banner_layout = QHBoxLayout(self.best_banner)
        banner_layout.setContentsMargins(14, 10, 14, 10)
        banner_layout.setSpacing(12)

        self.best_summary_label = QLabel("Nenhum resultado carregado ainda. Execute uma otimização ou importe uma planilha.")
        self.best_summary_label.setWordWrap(True)
        self.best_summary_label.setStyleSheet("background: transparent; border: none;")

        self.copy_best_btn = QPushButton("📋 Copiar Vetor X")
        self.copy_best_btn.setEnabled(False)
        self.copy_best_btn.clicked.connect(self._copy_best_vector)

        banner_layout.addWidget(self.best_summary_label, 1)
        banner_layout.addWidget(self.copy_best_btn)
        layout.addWidget(self.best_banner)

        # Inner Tabs: Table + Plot Studio
        self.tabs = QTabWidget()

        # Tab A: Table
        table_container = QWidget()
        t_layout = QVBoxLayout(table_container)
        t_layout.setContentsMargins(12, 12, 12, 12)
        self.results_table = ResultsTableWidget()
        t_layout.addWidget(self.results_table)
        self.tabs.addTab(table_container, "📋  Tabela de Resultados")

        # Tab B: Interactive Plot Studio
        self.tabs.addTab(self._build_plot_studio(), "📊  Estúdio de Gráficos (PyQtGraph)")

        layout.addWidget(self.tabs, 1)

    def _build_plot_studio(self) -> QWidget:
        page = QWidget()
        main_row = QHBoxLayout(page)
        main_row.setContentsMargins(10, 10, 10, 10)
        main_row.setSpacing(12)

        # Left control panel inside scroll area
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFixedWidth(296)

        ctrl_panel = QFrame()
        ctrl_panel.setProperty("card", True)
        c_layout = QVBoxLayout(ctrl_panel)
        c_layout.setContentsMargins(12, 12, 12, 12)
        c_layout.setSpacing(10)

        c_layout.addWidget(self._section_label("Tipo de Gráfico"))
        self.chart_type_combo = QComboBox()
        self.chart_type_combo.addItem("Scatter (Dispersão)", "scatter")
        self.chart_type_combo.addItem("Boxplot (Variáveis)", "boxplot")
        self.chart_type_combo.addItem("Histograma", "histogram")
        self.chart_type_combo.addItem("Parallel Coordinates (Curvas Paralelas)", "parallel")
        self.chart_type_combo.addItem("Sensibilidade (OAT)", "sensitivity")
        self.chart_type_combo.currentIndexChanged.connect(self._on_chart_type_changed)
        c_layout.addWidget(self.chart_type_combo)

        # Common dataset filters
        c_layout.addWidget(self._section_label("Filtro de Dados"))
        self.plot_valid_only = QCheckBox("Usar apenas indivíduos válidos")
        self.plot_valid_only.setChecked(True)
        self.plot_valid_only.toggled.connect(self.render_current_plot)
        c_layout.addWidget(self.plot_valid_only)

        gen_row = QHBoxLayout()
        self.plot_gen_min = QSpinBox()
        self.plot_gen_min.setPrefix("Gen ")
        self.plot_gen_min.setRange(0, 100000)
        self.plot_gen_min.valueChanged.connect(self.render_current_plot)
        self.plot_gen_max = QSpinBox()
        self.plot_gen_max.setPrefix("até ")
        self.plot_gen_max.setRange(0, 100000)
        self.plot_gen_max.valueChanged.connect(self.render_current_plot)
        gen_row.addWidget(self.plot_gen_min)
        gen_row.addWidget(self.plot_gen_max)
        c_layout.addLayout(gen_row)

        # Dynamic controls per chart type
        self.ctrl_stack = QStackedWidget()
        self.ctrl_stack.addWidget(self._build_scatter_controls())     # 0
        self.ctrl_stack.addWidget(self._build_boxplot_controls())     # 1
        self.ctrl_stack.addWidget(self._build_histogram_controls())   # 2
        self.ctrl_stack.addWidget(self._build_parallel_controls())    # 3
        self.ctrl_stack.addWidget(self._build_sensitivity_controls()) # 4
        c_layout.addWidget(self.ctrl_stack)

        # Export Image Section
        c_layout.addWidget(self._section_label("Exportar Imagem"))
        self.report_light_check = QCheckBox("Fundo Branco (Modo Relatório SAE)")
        self.report_light_check.setChecked(True)
        c_layout.addWidget(self.report_light_check)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Largura (px):"))
        self.export_width_spin = QSpinBox()
        self.export_width_spin.setRange(600, 4800)
        self.export_width_spin.setSingleStep(200)
        self.export_width_spin.setValue(1800)
        res_row.addWidget(self.export_width_spin)
        c_layout.addLayout(res_row)

        exp_btns = QHBoxLayout()
        exp_btns.setSpacing(6)
        self.btn_exp_png = QPushButton("PNG")
        self.btn_exp_png.setProperty("variant", "primary")
        self.btn_exp_png.clicked.connect(lambda: self.export_current_plot("png"))
        self.btn_exp_svg = QPushButton("SVG")
        self.btn_exp_svg.clicked.connect(lambda: self.export_current_plot("svg"))
        self.btn_exp_jpg = QPushButton("JPG")
        self.btn_exp_jpg.clicked.connect(lambda: self.export_current_plot("jpg"))
        exp_btns.addWidget(self.btn_exp_png)
        exp_btns.addWidget(self.btn_exp_svg)
        exp_btns.addWidget(self.btn_exp_jpg)
        c_layout.addLayout(exp_btns)

        c_layout.addStretch(1)
        ctrl_scroll.setWidget(ctrl_panel)
        main_row.addWidget(ctrl_scroll)

        # Right interactive PyQtGraph canvas
        canvas_card = QFrame()
        canvas_card.setProperty("card", True)
        canvas_layout = QVBoxLayout(canvas_card)
        canvas_layout.setContentsMargins(8, 8, 8, 8)

        self.plot_canvas = pg.GraphicsLayoutWidget()
        self.plot_canvas.setBackground(PALETTE["bg_plot_dark"])
        canvas_layout.addWidget(self.plot_canvas)
        main_row.addWidget(canvas_card, 1)

        return page

    def _section_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setProperty("role", "section_title")
        return lbl

    def _build_scatter_controls(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 4)
        v.setSpacing(6)

        v.addWidget(QLabel("Eixo X:"))
        self.scatter_x = QComboBox()
        self.scatter_x.currentIndexChanged.connect(self.render_current_plot)
        v.addWidget(self.scatter_x)

        v.addWidget(QLabel("Eixo Y:"))
        self.scatter_y = QComboBox()
        self.scatter_y.currentIndexChanged.connect(self.render_current_plot)
        v.addWidget(self.scatter_y)

        v.addWidget(QLabel("Cor (Eixo Z):"))
        self.scatter_color = QComboBox()
        self.scatter_color.currentIndexChanged.connect(self.render_current_plot)
        v.addWidget(self.scatter_color)

        v.addWidget(QLabel("Mapa de Cores:"))
        self.scatter_cmap = QComboBox()
        self.scatter_cmap.addItems(["viridis", "plasma", "turbo", "inferno"])
        self.scatter_cmap.currentIndexChanged.connect(self.render_current_plot)
        v.addWidget(self.scatter_cmap)

        self.scatter_best_check = QCheckBox("Destacar Melhor Indivíduo (★)")
        self.scatter_best_check.setChecked(True)
        self.scatter_best_check.toggled.connect(self.render_current_plot)
        v.addWidget(self.scatter_best_check)
        return w

    def _build_boxplot_controls(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 4)
        v.setSpacing(6)

        v.addWidget(QLabel("Variáveis no Boxplot:"))
        self.box_vars_list = QListWidget()
        self.box_vars_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.box_vars_list.setMaximumHeight(160)
        self.box_vars_list.itemSelectionChanged.connect(self.render_current_plot)
        v.addWidget(self.box_vars_list)

        sel_row = QHBoxLayout()
        all_btn = QPushButton("Todas")
        all_btn.clicked.connect(lambda: self._select_all_list(self.box_vars_list, True))
        none_btn = QPushButton("Limpar")
        none_btn.clicked.connect(lambda: self._select_all_list(self.box_vars_list, False))
        sel_row.addWidget(all_btn)
        sel_row.addWidget(none_btn)
        v.addLayout(sel_row)

        self.box_norm_check = QCheckBox("Normalizar limites [0, 1]")
        self.box_norm_check.setChecked(True)
        self.box_norm_check.toggled.connect(self.render_current_plot)
        v.addWidget(self.box_norm_check)
        return w

    def _build_histogram_controls(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 4)
        v.setSpacing(6)

        v.addWidget(QLabel("Variável / Métrica:"))
        self.hist_col = QComboBox()
        self.hist_col.currentIndexChanged.connect(self.render_current_plot)
        v.addWidget(self.hist_col)

        bins_row = QHBoxLayout()
        bins_row.addWidget(QLabel("Nº de Bins:"))
        self.hist_bins = QSpinBox()
        self.hist_bins.setRange(5, 120)
        self.hist_bins.setValue(25)
        self.hist_bins.valueChanged.connect(self.render_current_plot)
        bins_row.addWidget(self.hist_bins)
        v.addLayout(bins_row)

        self.hist_kde_check = QCheckBox("Sobrepor Curva KDE")
        self.hist_kde_check.setChecked(True)
        self.hist_kde_check.toggled.connect(self.render_current_plot)
        v.addWidget(self.hist_kde_check)

        self.hist_stats_check = QCheckBox("Linhas de Média e Mediana")
        self.hist_stats_check.setChecked(True)
        self.hist_stats_check.toggled.connect(self.render_current_plot)
        v.addWidget(self.hist_stats_check)
        return w

    def _build_parallel_controls(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 4)
        v.setSpacing(6)

        v.addWidget(QLabel("Eixos (selecione ≥ 2):"))
        self.par_vars_list = QListWidget()
        self.par_vars_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.par_vars_list.setMaximumHeight(140)
        self.par_vars_list.itemSelectionChanged.connect(self.render_current_plot)
        v.addWidget(self.par_vars_list)

        sel_row = QHBoxLayout()
        all_btn = QPushButton("Todas")
        all_btn.clicked.connect(lambda: self._select_all_list(self.par_vars_list, True))
        none_btn = QPushButton("Limpar")
        none_btn.clicked.connect(lambda: self._select_all_list(self.par_vars_list, False))
        sel_row.addWidget(all_btn)
        sel_row.addWidget(none_btn)
        v.addLayout(sel_row)

        v.addWidget(QLabel("Eixo final (Métrica):"))
        self.par_metric_axis = QComboBox()
        self.par_metric_axis.addItem("Pontuação (Score)", "Score")
        self.par_metric_axis.addItem("Fitness (fit)", "fit")
        self.par_metric_axis.addItem("Nenhum (apenas variáveis)", "")
        self.par_metric_axis.currentIndexChanged.connect(self._on_par_metric_axis_changed)
        v.addWidget(self.par_metric_axis)

        v.addWidget(QLabel("Colorir curvas por:"))
        self.par_color = QComboBox()
        self.par_color.currentIndexChanged.connect(self.render_current_plot)
        v.addWidget(self.par_color)

        v.addWidget(QLabel("Mapa de Cores:"))
        self.par_cmap = QComboBox()
        self.par_cmap.addItems(["viridis", "plasma", "turbo", "inferno"])
        self.par_cmap.currentIndexChanged.connect(self.render_current_plot)
        v.addWidget(self.par_cmap)

        self.par_top_label = QLabel("Filtrar Melhores: Top 100%")
        v.addWidget(self.par_top_label)
        self.par_top_slider = QSlider(Qt.Orientation.Horizontal)
        self.par_top_slider.setRange(5, 100)
        self.par_top_slider.setValue(100)
        self.par_top_slider.valueChanged.connect(self._on_par_sliders_changed)
        v.addWidget(self.par_top_slider)

        self.par_opacity_label = QLabel("Opacidade das Curvas: 45%")
        v.addWidget(self.par_opacity_label)
        self.par_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.par_opacity_slider.setRange(10, 100)
        self.par_opacity_slider.setValue(45)
        self.par_opacity_slider.valueChanged.connect(self._on_par_sliders_changed)
        v.addWidget(self.par_opacity_slider)

        self.par_best_check = QCheckBox("Destacar Melhor Indivíduo")
        self.par_best_check.setChecked(True)
        self.par_best_check.toggled.connect(self.render_current_plot)
        v.addWidget(self.par_best_check)
        return w

    def _build_sensitivity_controls(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 4, 0, 4)
        v.setSpacing(8)

        info = QLabel(
            "Varia cada variável de projeto individualmente de lb até ub mantendo as demais fixas no Melhor Indivíduo."
        )
        info.setWordWrap(True)
        info.setProperty("role", "muted")
        v.addWidget(info)

        row = QHBoxLayout()
        row.addWidget(QLabel("Passos / variável:"))
        self.sens_steps_spin = QSpinBox()
        self.sens_steps_spin.setRange(4, 60)
        self.sens_steps_spin.setValue(12)
        row.addWidget(self.sens_steps_spin)
        v.addLayout(row)

        self.run_sens_btn = QPushButton("🔬 Rodar Análise de Sensibilidade")
        self.run_sens_btn.setProperty("variant", "success")
        self.run_sens_btn.clicked.connect(self._run_sensitivity)
        v.addWidget(self.run_sens_btn)

        self.export_sens_btn = QPushButton("💾 Exportar Sensibilidade (.xlsx)")
        self.export_sens_btn.setEnabled(False)
        self.export_sens_btn.clicked.connect(self._export_sensitivity)
        v.addWidget(self.export_sens_btn)
        return w

    def _select_all_list(self, list_widget: QListWidget, select: bool) -> None:
        list_widget.blockSignals(True)
        for i in range(list_widget.count()):
            list_widget.item(i).setSelected(select)
        list_widget.blockSignals(False)
        self.render_current_plot()

    def _on_par_metric_axis_changed(self) -> None:
        metric = self.par_metric_axis.currentData() or ""
        if metric in ("Score", "fit") and self.par_color.currentText() in ("Score", "fit", ""):
            idx = self.par_color.findText(metric)
            if idx >= 0:
                self.par_color.blockSignals(True)
                self.par_color.setCurrentIndex(idx)
                self.par_color.blockSignals(False)
        self.render_current_plot()

    def _on_par_sliders_changed(self) -> None:
        self.par_top_label.setText(f"Filtrar Melhores: Top {self.par_top_slider.value()}%")
        self.par_opacity_label.setText(f"Opacidade das Curvas: {self.par_opacity_slider.value()}%")
        self.render_current_plot()

    def _on_chart_type_changed(self, index: int) -> None:
        self.ctrl_stack.setCurrentIndex(index)
        self.render_current_plot()

    def set_optimization_result(self, out: dict, config: OptimizationConfig | None = None) -> None:
        """Load the results from a completed (or stopped) AeroGA optimization run."""
        self._out = out
        self._config = config
        self._sens_df = pd.DataFrame()
        self.export_sens_btn.setEnabled(False)

        self._objective = out.get("objective", "minimize")
        self._min_values = out.get("min_values")
        self._max_values = out.get("max_values")
        var_names = out.get("var_names")

        df = out_to_dataframe(out, var_names=var_names, valid_only=False)
        self._load_dataframe_internal(df, var_names=var_names, objective=self._objective)

    def _load_dataframe_internal(
        self, df: pd.DataFrame, var_names: list[str] | None = None, objective: str = "minimize"
    ) -> None:
        self._df = df.reset_index(drop=True)
        self._objective = objective

        meta_cols = {"gen", "fit", "Score", "valid"}
        if var_names:
            self._var_cols = [c for c in var_names if c in self._df.columns]
        else:
            self._var_cols = [c for c in self._df.columns if c not in meta_cols]

        self._all_numeric_cols = [
            c for c in self._df.columns if c != "valid" and pd.api.types.is_numeric_dtype(self._df[c])
        ]

        # Best individual computation
        self._best_row = None
        if not self._df.empty and "fit" in self._df.columns:
            sub = self._df[self._df["valid"] == True] if "valid" in self._df.columns else self._df  # noqa: E712
            if sub.empty:
                sub = self._df
            idx = sub["fit"].idxmax() if objective == "maximize" else sub["fit"].idxmin()
            self._best_row = self._df.loc[idx]

        self._update_best_banner()
        self.results_table.set_dataframe(self._df, objective=objective)
        self._populate_plot_selectors()
        self.render_current_plot()

    def _update_best_banner(self) -> None:
        if self._best_row is None or self._df.empty:
            self.best_summary_label.setText("Nenhum resultado disponível.")
            self.copy_best_btn.setEnabled(False)
            return

        best_fit = self._best_row.get("fit", np.nan)
        best_score = self._best_row.get("Score", np.nan)
        best_gen = self._best_row.get("gen", "—")
        valid_pct = (
            100.0 * float((self._df["valid"] == True).mean())  # noqa: E712
            if "valid" in self._df.columns
            else 100.0
        )

        var_preview = ", ".join(f"{c}={self._best_row[c]:.4g}" for c in self._var_cols[:8])
        if len(self._var_cols) > 8:
            var_preview += f", ... (+{len(self._var_cols) - 8})"

        score_txt = "∞" if (pd.isna(best_score) or not np.isfinite(best_score)) else f"{float(best_score):.5g}"
        self.best_summary_label.setText(
            f"★ Melhor Indivíduo (Gen {best_gen})  |  Fitness: {float(best_fit):.6g}  |  Score: {score_txt}  |  "
            f"Válidos: {valid_pct:.1f}% ({len(self._df)} avaliações)\n"
            f"Vetor X: [{var_preview}]"
        )
        self.copy_best_btn.setEnabled(True)

    def _populate_plot_selectors(self) -> None:
        widgets = (
            self.scatter_x, self.scatter_y, self.scatter_color,
            self.hist_col, self.par_color,
            self.box_vars_list, self.par_vars_list,
            self.plot_gen_min, self.plot_gen_max,
        )
        for w in widgets:
            w.blockSignals(True)

        self.scatter_x.clear()
        self.scatter_y.clear()
        self.scatter_color.clear()
        self.hist_col.clear()
        self.par_color.clear()
        self.box_vars_list.clear()
        self.par_vars_list.clear()

        if self._all_numeric_cols:
            self.scatter_x.addItems(self._all_numeric_cols)
            self.scatter_y.addItems(self._all_numeric_cols)
            self.hist_col.addItems(self._all_numeric_cols)

            # Default Scatter: X = first variable, Y = fit (or second variable), Color = fit / gen
            if "fit" in self._all_numeric_cols:
                self.scatter_y.setCurrentText("fit")
            elif len(self._all_numeric_cols) > 1:
                self.scatter_y.setCurrentIndex(1)

            self.scatter_color.addItem("(Sem cor Z)", "")
            for c in self._all_numeric_cols:
                self.scatter_color.addItem(c, c)
            if "gen" in self._all_numeric_cols:
                self.scatter_color.setCurrentText("gen")
            elif "fit" in self._all_numeric_cols:
                self.scatter_color.setCurrentText("fit")

            for c in self._all_numeric_cols:
                self.par_color.addItem(c, c)
            default_metric = self.par_metric_axis.currentData() or "Score"
            if default_metric in self._all_numeric_cols:
                self.par_color.setCurrentText(default_metric)
            elif "fit" in self._all_numeric_cols:
                self.par_color.setCurrentText("fit")

            if "fit" in self._all_numeric_cols:
                self.hist_col.setCurrentText("fit")

        for col in self._var_cols:
            item_b = QListWidgetItem(col)
            self.box_vars_list.addItem(item_b)
            item_b.setSelected(True)

            item_p = QListWidgetItem(col)
            self.par_vars_list.addItem(item_p)
            item_p.setSelected(True)

        if not self._df.empty and "gen" in self._df.columns:
            gmin, gmax = int(self._df["gen"].min()), int(self._df["gen"].max())
            self.plot_gen_min.setRange(gmin, gmax)
            self.plot_gen_max.setRange(gmin, gmax)
            self.plot_gen_min.setValue(gmin)
            self.plot_gen_max.setValue(gmax)

        for w in widgets:
            w.blockSignals(False)

    def _filtered_plot_df(self) -> pd.DataFrame:
        if self._df.empty:
            return self._df
        df = self._df
        if self.plot_valid_only.isChecked() and "valid" in df.columns:
            valid_df = df[df["valid"] == True]  # noqa: E712
            if not valid_df.empty:
                df = valid_df
        if "gen" in df.columns:
            gmin, gmax = self.plot_gen_min.value(), self.plot_gen_max.value()
            if gmin <= gmax:
                df = df[(df["gen"] >= gmin) & (df["gen"] <= gmax)]
        return df

    def render_current_plot(self, *_args, light_mode: bool = False) -> None:
        chart_type = self.chart_type_combo.currentData() or "scatter"
        df = self._filtered_plot_df()

        if chart_type == "scatter":
            x_col = self.scatter_x.currentText()
            y_col = self.scatter_y.currentText()
            c_col = self.scatter_color.currentData() or None
            best = self._best_row if self.scatter_best_check.isChecked() else None
            render_scatter(
                self.plot_canvas,
                df,
                x_col,
                y_col,
                color_col=c_col,
                colormap_name=self.scatter_cmap.currentText(),
                best_row=best,
                light_mode=light_mode,
            )
        elif chart_type == "boxplot":
            selected = [it.text() for it in self.box_vars_list.selectedItems()] or self._var_cols
            render_boxplot(
                self.plot_canvas,
                df,
                selected,
                min_values=self._min_values,
                max_values=self._max_values,
                all_var_names=self._var_cols,
                normalized=self.box_norm_check.isChecked(),
                light_mode=light_mode,
            )
        elif chart_type == "histogram":
            col = self.hist_col.currentText()
            render_histogram(
                self.plot_canvas,
                df,
                col,
                bins=self.hist_bins.value(),
                show_kde=self.hist_kde_check.isChecked(),
                show_stats=self.hist_stats_check.isChecked(),
                light_mode=light_mode,
            )
        elif chart_type == "parallel":
            selected = [it.text() for it in self.par_vars_list.selectedItems()] or self._var_cols
            metric_col = self.par_metric_axis.currentData() or None
            best = self._best_row if self.par_best_check.isChecked() else None
            render_parallel_coordinates(
                self.plot_canvas,
                df,
                selected,
                color_col=self.par_color.currentText() or metric_col or "fit",
                colormap_name=self.par_cmap.currentText(),
                min_values=self._min_values,
                max_values=self._max_values,
                all_var_names=self._var_cols,
                opacity=self.par_opacity_slider.value() / 100.0,
                top_percent=self.par_top_slider.value(),
                objective=self._objective,
                best_row=best,
                light_mode=light_mode,
                metric_col=metric_col,
            )
        elif chart_type == "sensitivity":
            render_sensitivity(self.plot_canvas, self._sens_df, light_mode=light_mode)

    def _copy_best_vector(self) -> None:
        if self._best_row is None:
            return
        vec = [
            int(self._best_row[c]) if isinstance(self._best_row[c], (int, np.integer)) else float(self._best_row[c])
            for c in self._var_cols
        ]
        QApplication.clipboard().setText(str(vec))
        QMessageBox.information(self, "Copiado", f"Vetor X copiado para a área de transferência:\n{vec}")

    def import_external_results(self) -> None:
        out_dir = str(get_output_dir("Results_AeroGA"))
        path, _ = QFileDialog.getOpenFileName(
            self, "Importar Resultados Anteriores", out_dir, "Planilhas (*.xlsx *.csv)"
        )
        if not path:
            return
        try:
            df = load_results_file(path)
            self._out = None
            self._config = None
            self._min_values = None
            self._max_values = None
            self._load_dataframe_internal(df)
        except Exception as exc:
            QMessageBox.warning(self, "Erro ao Importar", f"Falha ao abrir arquivo:\n{exc}")

    def export_data_dialog(self) -> None:
        if self._df.empty:
            QMessageBox.information(self, "Sem Dados", "Não há resultados carregados para exportar.")
            return

        out_dir = get_output_dir("Results_AeroGA")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Dados da Otimização",
            str(out_dir / "AeroGA_results.xlsx"),
            "Excel (*.xlsx);;CSV (*.csv);;JSON (*.json)",
        )
        if not path:
            return
        try:
            if self._out is not None:
                export_results(self._out, path, var_names=self._var_cols)
            else:
                target = Path(path)
                if target.suffix.lower() == ".csv":
                    self._df.to_csv(target, index=False)
                elif target.suffix.lower() == ".json":
                    self._df.to_json(target, orient="records", indent=2)
                else:
                    self._df.to_excel(target, index=False)
            QMessageBox.information(self, "Dados Exportados", f"Arquivo salvo em:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Erro ao Exportar", str(exc))

    def export_current_plot(self, fmt: str = "png", file_path: str | None = None) -> Path | None:
        if file_path is None:
            out_dir = get_output_dir("Results_AeroGA")
            chart_name = self.chart_type_combo.currentData() or "chart"
            filter_map = {
                "png": "PNG Image (*.png)",
                "svg": "SVG Vector (*.svg)",
                "jpg": "JPEG Image (*.jpg)",
            }
            path, _ = QFileDialog.getSaveFileName(
                self,
                f"Exportar Gráfico ({fmt.upper()})",
                str(out_dir / f"aeroga_{chart_name}.{fmt}"),
                filter_map.get(fmt, "PNG Image (*.png)"),
            )
            if not path:
                return None
        else:
            path = file_path

        try:
            saved = export_graphics_scene(
                self.plot_canvas,
                path,
                width=self.export_width_spin.value(),
                rerender_fn=lambda lm: self.render_current_plot(light_mode=lm),
                light_mode=self.report_light_check.isChecked(),
            )
            if file_path is None:
                QMessageBox.information(self, "Gráfico Exportado", f"Imagem salva em:\n{saved}")
            return saved
        except Exception as exc:
            if file_path is None:
                QMessageBox.warning(self, "Erro ao Exportar Gráfico", str(exc))
                return None
            raise

    def _run_sensitivity(self) -> None:
        if self._config is None or self._best_row is None:
            QMessageBox.information(
                self,
                "Sensibilidade Indisponível",
                "Execute uma otimização na aba Configuração para rodar a análise de sensibilidade sobre a função ativa.",
            )
            return

        best_ind = [
            int(self._best_row[c]) if isinstance(self._best_row[c], (int, np.integer)) else float(self._best_row[c])
            for c in self._var_cols
        ]
        self.run_sens_btn.setEnabled(False)
        self.run_sens_btn.setText("Calculando...")

        self._sens_worker = SensitivityWorker(
            self._config, best_ind, steps_per_var=self.sens_steps_spin.value(), parent=self
        )
        self._sens_worker.sensitivity_finished.connect(self._on_sensitivity_done)
        self._sens_worker.error_occurred.connect(self._on_sensitivity_error)
        self._sens_worker.start()

    def _on_sensitivity_done(self, df: pd.DataFrame) -> None:
        self.run_sens_btn.setEnabled(True)
        self.run_sens_btn.setText("🔬 Rodar Análise de Sensibilidade")
        self._sens_df = df
        self.export_sens_btn.setEnabled(not df.empty)
        self.render_current_plot()

    def _on_sensitivity_error(self, err: str) -> None:
        self.run_sens_btn.setEnabled(True)
        self.run_sens_btn.setText("🔬 Rodar Análise de Sensibilidade")
        QMessageBox.critical(self, "Erro na Sensibilidade", err)

    def _export_sensitivity(self) -> None:
        if self._sens_df.empty:
            return
        out_dir = get_output_dir("Results_AeroGA")
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar Sensibilidade", str(out_dir / "sensibility.xlsx"), "Excel (*.xlsx);;CSV (*.csv)"
        )
        if not path:
            return
        if path.lower().endswith(".csv"):
            self._sens_df.to_csv(path, index=False)
        else:
            self._sens_df.to_excel(path, index=False)
        QMessageBox.information(self, "Exportado", f"Análise de sensibilidade salva em:\n{path}")
