"""Page 2 — Real-Time Telemetry Monitor with PyQtGraph live charts, KPI cards, and log console."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from AeroGA.GUI.plots.exporters import export_graphics_scene, export_widget_snapshot
from AeroGA.GUI.theme import PALETTE, style_plot_widget
from AeroGA.GUI.widgets.kpi_card import KpiCard
from AeroGA.Utilities.paths import get_output_dir


class MonitorPage(QWidget):
    """Live telemetry dashboard displaying Best Fit, Average Fit, Diversity, KPIs, and Logs."""

    pause_requested = pyqtSignal()
    stop_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._gens: list[int] = []
        self._best_fits: list[float] = []
        self._avg_fits: list[float] = []
        self._diversities: list[float] = []
        self._expected_divs: list[float] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(12)

        # Top header & execution controls
        top_bar = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Monitoramento")
        title.setProperty("role", "page_title")
        self.run_subtitle = QLabel("Aguardando início de uma otimização...")
        self.run_subtitle.setProperty("role", "page_subtitle")
        title_box.addWidget(title)
        title_box.addWidget(self.run_subtitle)
        top_bar.addLayout(title_box, 1)

        self.pause_btn = QPushButton("⏸  Pausar")
        self.pause_btn.setProperty("variant", "warning")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.pause_requested.emit)

        self.stop_btn = QPushButton("⏹  Parar")
        self.stop_btn.setProperty("variant", "danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested.emit)

        top_bar.addWidget(self.pause_btn)
        top_bar.addWidget(self.stop_btn)
        layout.addLayout(top_bar)

        # KPI Cards Row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.kpi_gen = KpiCard("Geração", "0 / 0", "0%", PALETTE["accent"])
        self.kpi_best = KpiCard("Melhor Fitness", "—", "Global", PALETTE["success"])
        self.kpi_score = KpiCard("Melhor Score", "—", "1 / fit", PALETTE["primary"])
        self.kpi_avg = KpiCard("Fitness Médio", "—", "População válida", PALETTE["warning"])
        self.kpi_div = KpiCard("Diversidade", "—", "Métrica L1", PALETTE["purple"])
        self.kpi_time = KpiCard("Tempo / ETA", "0.0 s", "Válidos: —", PALETTE["accent"])
        for card in (self.kpi_gen, self.kpi_best, self.kpi_score, self.kpi_avg, self.kpi_div, self.kpi_time):
            kpi_row.addWidget(card, 1)
        layout.addLayout(kpi_row)

        # Plot toolbar
        plot_bar = QHBoxLayout()
        plot_bar.setSpacing(14)

        self.log_y_check = QCheckBox("Escala Log Y (Fitness)")
        self.log_y_check.toggled.connect(self._update_plot_modes)

        self.overlay_avg_check = QCheckBox("Sobrepor Médio no gráfico de Melhor")
        self.overlay_avg_check.setChecked(True)
        self.overlay_avg_check.toggled.connect(self._refresh_curves)

        self.expected_div_check = QCheckBox("Mostrar Diversidade Esperada")
        self.expected_div_check.setChecked(True)
        self.expected_div_check.toggled.connect(self._refresh_curves)

        self.white_export_check = QCheckBox("Fundo Branco ao Exportar")
        self.white_export_check.setChecked(True)

        self.export_panel_btn = QPushButton("📷 Exportar Painel")
        self.export_panel_btn.clicked.connect(self._export_dashboard)

        plot_bar.addWidget(self.log_y_check)
        plot_bar.addWidget(self.overlay_avg_check)
        plot_bar.addWidget(self.expected_div_check)
        plot_bar.addStretch(1)
        plot_bar.addWidget(self.white_export_check)
        plot_bar.addWidget(self.export_panel_btn)
        layout.addLayout(plot_bar)

        # Main vertical splitter: Charts (top) + Collapsible Log Console (bottom)
        splitter = QSplitter(Qt.Orientation.Vertical)

        # Charts Container
        self.charts_container = QWidget()
        charts_layout = QVBoxLayout(self.charts_container)
        charts_layout.setContentsMargins(0, 0, 0, 0)
        charts_layout.setSpacing(10)

        # Top row: Best Fit & Average Fit side-by-side
        fit_row = QHBoxLayout()
        fit_row.setSpacing(10)

        self.best_plot = pg.PlotWidget()
        self.avg_plot = pg.PlotWidget()
        self.div_plot = pg.PlotWidget()

        self._style_all_plots(light_mode=False)

        self.best_legend = self.best_plot.addLegend(offset=(10, 10))
        self.best_curve = self.best_plot.plot(
            [], [], pen=pg.mkPen(PALETTE["success"], width=2.6), name="Melhor Fitness"
        )
        self.best_overlay_avg_curve = self.best_plot.plot(
            [], [], pen=pg.mkPen(PALETTE["warning"], width=1.6, style=Qt.PenStyle.DashLine), name="Fitness Médio"
        )

        self.avg_curve = self.avg_plot.plot(
            [], [], pen=pg.mkPen(PALETTE["warning"], width=2.4), name="Fitness Médio"
        )

        self.div_legend = self.div_plot.addLegend(offset=(10, 10))
        self.div_curve = self.div_plot.plot(
            [], [], pen=pg.mkPen(PALETTE["purple"], width=2.4), name="Diversidade Atual"
        )
        self.exp_div_curve = self.div_plot.plot(
            [], [], pen=pg.mkPen(PALETTE["accent"], width=1.6, style=Qt.PenStyle.DotLine), name="Diversidade Esperada"
        )

        fit_row.addWidget(self._wrap_plot_card(self.best_plot, "best_fitness"), 1)
        fit_row.addWidget(self._wrap_plot_card(self.avg_plot, "avg_fitness"), 1)
        charts_layout.addLayout(fit_row, 3)
        charts_layout.addWidget(self._wrap_plot_card(self.div_plot, "diversity"), 2)

        splitter.addWidget(self.charts_container)

        # Bottom Log Console
        log_frame = QFrame()
        log_frame.setProperty("card", True)
        log_layout = QVBoxLayout(log_frame)
        log_layout.setContentsMargins(10, 8, 10, 8)
        log_layout.setSpacing(4)

        log_hdr = QHBoxLayout()
        log_lbl = QLabel("Console de Telemetria & Logs")
        log_lbl.setProperty("role", "section_title")
        clear_log_btn = QPushButton("Limpar")
        clear_log_btn.setMaximumWidth(80)
        clear_log_btn.clicked.connect(lambda: self.log_console.clear())
        log_hdr.addWidget(log_lbl)
        log_hdr.addStretch(1)
        log_hdr.addWidget(clear_log_btn)
        log_layout.addLayout(log_hdr)

        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(1500)
        self.log_console.setStyleSheet(
            "font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 11px;"
        )
        log_layout.addWidget(self.log_console)
        splitter.addWidget(log_frame)

        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([520, 120])
        layout.addWidget(splitter, 1)

    def _wrap_plot_card(self, plot_widget: pg.PlotWidget, export_prefix: str) -> QFrame:
        frame = QFrame()
        frame.setProperty("card", True)
        v = QVBoxLayout(frame)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(4)
        v.addWidget(plot_widget, 1)

        row = QHBoxLayout()
        row.addStretch(1)
        btn = QPushButton("Salvar PNG/SVG")
        btn.setMaximumHeight(24)
        btn.setStyleSheet("padding: 2px 10px; font-size: 11px;")
        btn.clicked.connect(lambda _=False, pw=plot_widget, pfx=export_prefix: self._export_single_plot(pw, pfx))
        row.addWidget(btn)
        v.addLayout(row)
        return frame

    def _style_all_plots(self, light_mode: bool = False) -> None:
        style_plot_widget(
            self.best_plot,
            title="Melhor Fitness vs. Geração",
            left_label="Melhor Fitness",
            bottom_label="Geração",
            light_mode=light_mode,
        )
        style_plot_widget(
            self.avg_plot,
            title="Fitness Médio da População (Válidos)",
            left_label="Fitness Médio",
            bottom_label="Geração",
            light_mode=light_mode,
        )
        style_plot_widget(
            self.div_plot,
            title="Diversidade da População vs. Geração",
            left_label="Diversidade",
            bottom_label="Geração",
            light_mode=light_mode,
        )

    def reset_for_run(self, function_name: str, total_gens: int, pop_size: int) -> None:
        self._gens.clear()
        self._best_fits.clear()
        self._avg_fits.clear()
        self._diversities.clear()
        self._expected_divs.clear()

        self.best_curve.setData([], [])
        self.best_overlay_avg_curve.setData([], [])
        self.avg_curve.setData([], [])
        self.div_curve.setData([], [])
        self.exp_div_curve.setData([], [])

        self.run_subtitle.setText(
            f"Executando '{function_name}' · População: {pop_size} · Gerações: {total_gens}"
        )
        self.kpi_gen.set_metric(f"0 / {total_gens}", "0%")
        self.kpi_best.set_metric("—", "Global")
        self.kpi_score.set_metric("—", "Score")
        self.kpi_avg.set_metric("—", "População válida")
        self.kpi_div.set_metric("—", "Métrica L1")
        self.kpi_time.set_metric("0.0 s", "Estimando ETA...")
        self.set_running_state(True)

    def set_running_state(self, running: bool, paused: bool = False) -> None:
        self.pause_btn.setEnabled(running)
        self.stop_btn.setEnabled(running)
        self.pause_btn.setText("▶  Retomar" if paused else "⏸  Pausar")

    def on_generation_update(self, data: dict) -> None:
        gen = int(data["generation"])
        total = int(data["total_generations"])
        best_fit = float(data["best_fit_global"])
        avg_fit = data["avg_fit"]
        div = float(data["diversity"])
        exp_div = float(data.get("expected_diversity", np.nan))
        score = data.get("score_global")
        elapsed = float(data.get("elapsed_time", 0.0))
        valid_ratio = float(data.get("valid_ratio", 1.0)) * 100.0

        self._gens.append(gen)
        self._best_fits.append(best_fit)
        self._avg_fits.append(float(avg_fit) if avg_fit is not None else np.nan)
        self._diversities.append(div)
        self._expected_divs.append(exp_div)

        # Update KPI cards
        pct = int(round(100.0 * gen / max(total, 1)))
        self.kpi_gen.set_metric(f"{gen} / {total}", f"{pct}% concluído")
        self.kpi_best.set_metric(f"{best_fit:.6g}", f"Gen atual: {data['best_fit_gen']:.4g}")
        score_str = "∞" if (score is None or not math.isfinite(score)) else f"{score:.5g}"
        self.kpi_score.set_metric(score_str, "Melhor global")
        avg_str = f"{avg_fit:.6g}" if avg_fit is not None else "N/A"
        self.kpi_avg.set_metric(avg_str, f"Válidos: {valid_ratio:.0f}%")
        self.kpi_div.set_metric(f"{div:.4f}", f"Alvo: {exp_div:.3f}")

        eta = (elapsed / max(gen, 1)) * max(total - gen, 0)
        elapsed_str = f"{elapsed:.1f}s" if elapsed < 60 else f"{elapsed / 60:.1f}m"
        eta_str = f"ETA: {eta:.1f}s" if eta < 60 else f"ETA: {eta / 60:.1f}m"
        self.kpi_time.set_metric(elapsed_str, eta_str)

        self._refresh_curves()

    def _update_plot_modes(self) -> None:
        log_y = self.log_y_check.isChecked()
        # Only enable log scale when plotted values are strictly positive
        has_nonpos_best = any(v <= 0 for v in self._best_fits if np.isfinite(v))
        has_nonpos_avg = any(v <= 0 for v in self._avg_fits if np.isfinite(v))
        self.best_plot.setLogMode(x=False, y=(log_y and not has_nonpos_best))
        self.avg_plot.setLogMode(x=False, y=(log_y and not has_nonpos_avg))

    def _refresh_curves(self) -> None:
        if not self._gens:
            return
        x = np.asarray(self._gens, dtype=float)
        best = np.asarray(self._best_fits, dtype=float)
        avg = np.asarray(self._avg_fits, dtype=float)
        div = np.asarray(self._diversities, dtype=float)
        exp_div = np.asarray(self._expected_divs, dtype=float)

        self._update_plot_modes()

        self.best_curve.setData(x, best)
        if self.overlay_avg_check.isChecked():
            self.best_overlay_avg_curve.setData(x, avg, connect="finite")
        else:
            self.best_overlay_avg_curve.setData([], [])

        self.avg_curve.setData(x, avg, connect="finite")
        self.div_curve.setData(x, div)
        if self.expected_div_check.isChecked():
            self.exp_div_curve.setData(x, exp_div)
        else:
            self.exp_div_curve.setData([], [])

    def append_log(self, level: str, message: str) -> None:
        self.log_console.appendPlainText(message)

    def _export_single_plot(self, plot_widget: pg.PlotWidget, prefix: str) -> None:
        out_dir = get_output_dir("Results_AeroGA")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Gráfico",
            str(out_dir / f"{prefix}.png"),
            "PNG Image (*.png);;SVG Vector (*.svg);;JPEG Image (*.jpg)",
        )
        if not path:
            return
        try:
            export_graphics_scene(
                plot_widget,
                path,
                width=1600,
                rerender_fn=self._style_all_plots,
                light_mode=self.white_export_check.isChecked(),
            )
            QMessageBox.information(self, "Imagem Exportada", f"Gráfico salvo em:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Erro ao Exportar", str(exc))

    def _export_dashboard(self) -> None:
        out_dir = get_output_dir("Results_AeroGA")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar Painel de Telemetria",
            str(out_dir / "telemetry_dashboard.png"),
            "PNG Image (*.png);;JPEG Image (*.jpg)",
        )
        if not path:
            return
        try:
            export_widget_snapshot(self.charts_container, path)
            QMessageBox.information(self, "Painel Exportado", f"Imagem salva em:\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "Erro ao Exportar", str(exc))
