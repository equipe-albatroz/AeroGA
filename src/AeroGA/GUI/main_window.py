"""Main window orchestrating sidebar navigation, live optimization worker, and pages."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QWidget,
)

from AeroGA import settings
from AeroGA.GUI.pages.manual_page import ManualPage
from AeroGA.GUI.pages.monitor_page import MonitorPage
from AeroGA.GUI.pages.results_page import ResultsPage
from AeroGA.GUI.pages.setup_page import SetupPage
from AeroGA.GUI.widgets.sidebar import SidebarWidget
from AeroGA.GUI.worker import OptimizationConfig, OptimizationWorker
from AeroGA.Utilities.paths import get_resource_path


class MainWindow(QMainWindow):
    """AeroGA Optimization Hub."""

    _log_signal = pyqtSignal(str, str)
    optimization_finished = pyqtSignal(dict)
    optimization_error = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AeroGA Optimization Hub")
        self.resize(1380, 860)
        self.setMinimumSize(1060, 680)

        icon_path = get_resource_path("assets/albatroz.ico")
        if not icon_path.exists():
            icon_path = get_resource_path("assets/White_Albatroz.png")
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._worker: OptimizationWorker | None = None
        self._active_config: OptimizationConfig | None = None

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left Navigation Sidebar
        self.sidebar = SidebarWidget()
        root_layout.addWidget(self.sidebar)

        # Right Stacked Pages
        self.pages = QStackedWidget()
        self.setup_page = SetupPage()
        self.monitor_page = MonitorPage()
        self.results_page = ResultsPage()
        self.manual_page = ManualPage()

        self.pages.addWidget(self.setup_page)    # 0
        self.pages.addWidget(self.monitor_page)  # 1
        self.pages.addWidget(self.results_page)  # 2
        self.pages.addWidget(self.manual_page)   # 3
        root_layout.addWidget(self.pages, 1)

        # Wire navigation & actions
        self.sidebar.page_selected.connect(self.switch_page)
        self.setup_page.start_requested.connect(self.start_optimization)
        self.monitor_page.pause_requested.connect(self._toggle_pause)
        self.monitor_page.stop_requested.connect(self._stop_optimization)

        # Thread-safe log bridge from AeroGA.settings to MonitorPage console
        self._log_signal.connect(self.monitor_page.append_log)
        self._log_callback = lambda level, msg: self._log_signal.emit(level, msg)
        settings.add_log_listener(self._log_callback)

    def switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self.sidebar.set_active_page(index)

    def start_optimization(self, config: OptimizationConfig) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.warning(self, "Em Execução", "Já existe uma otimização em andamento.")
            return

        self._active_config = config
        self.setup_page.set_running(True)
        self.monitor_page.reset_for_run(
            config.function_name, config.num_generations, config.population_size
        )
        self.sidebar.set_status("Otimizando...", state="running", progress=0)
        self.switch_page(1)  # Jump straight to live telemetry!

        self._worker = OptimizationWorker(config, parent=self)
        self._worker.generation_updated.connect(self._on_generation_updated)
        self._worker.finished_optimization.connect(self._on_optimization_finished)
        self._worker.error_occurred.connect(self._on_optimization_error)
        self._worker.status_changed.connect(self._on_status_changed)
        self._worker.start()

    def _toggle_pause(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            paused = self._worker.toggle_pause()
            self.monitor_page.set_running_state(True, paused=paused)
            self.sidebar.set_status("Pausado" if paused else "Otimizando...", state="paused" if paused else "running")

    def _stop_optimization(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self.sidebar.set_status("Parando...", state="paused")

    def _on_status_changed(self, text: str) -> None:
        state = "paused" if "Paus" in text or "Parando" in text else "running"
        self.sidebar.set_status(text, state=state)

    def _on_generation_updated(self, payload: dict) -> None:
        self.monitor_page.on_generation_update(payload)
        gen = int(payload["generation"])
        total = max(1, int(payload["total_generations"]))
        pct = int(round(100.0 * gen / total))
        self.sidebar.set_status(f"Gen {gen}/{total}", state="running", progress=pct)

    def _on_optimization_finished(self, out: dict) -> None:
        self.setup_page.set_running(False)
        self.monitor_page.set_running_state(False)

        stopped = bool(out.get("stopped_early", False))
        status_txt = "Parado (Parcial)" if stopped else "Concluído"
        self.sidebar.set_status(status_txt, state="done", progress=100 if not stopped else None)

        self.results_page.set_optimization_result(out, config=self._active_config)
        self.monitor_page.run_subtitle.setText(
            f"{status_txt} em {out.get('elapsed_time', 0):.2f}s — Resultados prontos na aba 'Resultados'."
        )
        self.optimization_finished.emit(out)

    def _on_optimization_error(self, error_text: str) -> None:
        self.setup_page.set_running(False)
        self.monitor_page.set_running_state(False)
        self.sidebar.set_status("Erro na execução", state="error")
        self.monitor_page.append_log("ERROR", error_text)
        self.optimization_error.emit(error_text)
        QMessageBox.critical(
            self,
            "Erro durante a Otimização",
            f"Ocorreu um erro ao executar a otimização:\n\n{error_text[:1500]}",
        )

    def closeEvent(self, event) -> None:
        settings.remove_log_listener(self._log_callback)
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(3000)
        super().closeEvent(event)
