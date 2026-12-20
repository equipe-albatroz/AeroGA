"""Page 1 — Project Hub, Objective Function Discovery, Design Variables, and GA Configuration."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from AeroGA.GUI.widgets.variables_table import VariablesTableWidget
from AeroGA.GUI.worker import DryRunWorker, OptimizationConfig
from AeroGA.Utilities.external_loader import FunctionInfo, discover_functions
from AeroGA.Utilities.paths import get_output_dir, get_resource_path


class SetupPage(QWidget):
    """Configuration page for selecting external projects, fitness functions, bounds, and GA settings."""

    start_requested = pyqtSignal(object)  # OptimizationConfig

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._discovered_functions: dict[str, FunctionInfo] = {}
        self._dry_worker: DryRunWorker | None = None

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Scrollable body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(24, 20, 24, 20)
        body_layout.setSpacing(16)

        # Header
        header = QVBoxLayout()
        header.setSpacing(2)
        title = QLabel("Configuração")
        title.setProperty("role", "page_title")
        subtitle = QLabel(
            "Selecione qualquer projeto Python externo (ou os benchmarks integrados), configure as variáveis e execute o AeroGA."
        )
        subtitle.setProperty("role", "page_subtitle")
        header.addWidget(title)
        header.addWidget(subtitle)
        body_layout.addLayout(header)

        # Card 1: External Project & Objective Function
        body_layout.addWidget(self._build_project_card())

        # Card 2: Variables & Bounds
        body_layout.addWidget(self._build_variables_card())

        # Card 3: GA Hyperparameters
        body_layout.addWidget(self._build_ga_params_card())

        body_layout.addStretch(1)
        scroll.setWidget(body)
        root_layout.addWidget(scroll, 1)

        # Fixed bottom action bar
        root_layout.addWidget(self._build_action_bar())

        # Auto-load bundled fitness.py for immediate out-of-the-box usage
        default_fitness = get_resource_path("fitness.py")
        if default_fitness.exists():
            self.set_fitness_file(str(default_fitness))

    def _build_project_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        sec = QLabel("1. Projeto & Função Objetivo (Fitness)")
        sec.setProperty("role", "section_title")
        layout.addWidget(sec)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        # Row 0: Fitness .py file
        grid.addWidget(QLabel("Arquivo Python (.py):"), 0, 0)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("Selecione o arquivo .py que contém a função objetivo...")
        self.browse_file_btn = QPushButton("Procurar...")
        self.browse_file_btn.clicked.connect(self._browse_fitness_file)
        self.use_benchmarks_btn = QPushButton("Usar fitness.py")
        self.use_benchmarks_btn.setToolTip("Carrega o arquivo de funções benchmark incluído no AeroGA.")
        self.use_benchmarks_btn.clicked.connect(self._load_default_benchmarks)
        grid.addWidget(self.file_edit, 0, 1)
        grid.addWidget(self.browse_file_btn, 0, 2)
        grid.addWidget(self.use_benchmarks_btn, 0, 3)

        # Row 1: External Project Root
        grid.addWidget(QLabel("Pasta Raiz do Projeto:"), 1, 0)
        self.root_edit = QLineEdit()
        self.root_edit.setPlaceholderText("Diretório adicionado ao sys.path e usado como pasta de trabalho (cwd)...")
        self.browse_root_btn = QPushButton("Pasta...")
        self.browse_root_btn.clicked.connect(self._browse_project_root)
        grid.addWidget(self.root_edit, 1, 1, 1, 2)
        grid.addWidget(self.browse_root_btn, 1, 3)

        # Row 2: Optional external site-packages / venv
        grid.addWidget(QLabel("venv / site-packages (opcional):"), 2, 0)
        self.site_pkg_edit = QLineEdit()
        self.site_pkg_edit.setPlaceholderText(
            "Opcional (útil no .exe): pasta do venv ou site-packages externo com libs do projeto"
        )
        self.browse_venv_btn = QPushButton("Pasta...")
        self.browse_venv_btn.clicked.connect(self._browse_site_packages)
        grid.addWidget(self.site_pkg_edit, 2, 1, 1, 2)
        grid.addWidget(self.browse_venv_btn, 2, 3)

        # Row 3: Function selector + reload + dry run
        grid.addWidget(QLabel("Função Objetivo:"), 3, 0)
        self.function_combo = QComboBox()
        self.function_combo.currentTextChanged.connect(self._on_function_selected)
        self.reload_fn_btn = QPushButton("↻ Recarregar")
        self.reload_fn_btn.setToolTip("Re-escaneia o arquivo .py após edições no código.")
        self.reload_fn_btn.clicked.connect(self.reload_functions)
        self.dry_run_btn = QPushButton("🧪 Testar (Dry Run)")
        self.dry_run_btn.setProperty("variant", "primary")
        self.dry_run_btn.setToolTip("Avalia 1 indivíduo no ponto médio para validar a função e estimar o tempo.")
        self.dry_run_btn.clicked.connect(self._run_dry_test)
        grid.addWidget(self.function_combo, 3, 1)
        grid.addWidget(self.reload_fn_btn, 3, 2)
        grid.addWidget(self.dry_run_btn, 3, 3)

        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        # Function signature & docstring preview
        self.doc_preview = QTextEdit()
        self.doc_preview.setReadOnly(True)
        self.doc_preview.setMaximumHeight(82)
        self.doc_preview.setPlaceholderText("A assinatura e documentação (docstring) da função selecionada aparecerão aqui.")
        layout.addWidget(self.doc_preview)

        return card

    def _build_variables_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        sec = QLabel("2. Variáveis de Projeto (Domínio de Busca)")
        sec.setProperty("role", "section_title")
        layout.addWidget(sec)

        self.vars_table = VariablesTableWidget()
        layout.addWidget(self.vars_table)
        return card

    def _build_ga_params_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("card", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        sec = QLabel("3. Parâmetros do Algoritmo Genético")
        sec.setProperty("role", "section_title")
        layout.addWidget(sec)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)

        # Row 0: Population, Generations, Objective
        grid.addWidget(QLabel("População:"), 0, 0)
        self.pop_spin = QSpinBox()
        self.pop_spin.setRange(4, 10000)
        self.pop_spin.setValue(40)
        grid.addWidget(self.pop_spin, 0, 1)

        grid.addWidget(QLabel("Gerações:"), 0, 2)
        self.gen_spin = QSpinBox()
        self.gen_spin.setRange(1, 10000)
        self.gen_spin.setValue(40)
        grid.addWidget(self.gen_spin, 0, 3)

        grid.addWidget(QLabel("Objetivo:"), 0, 4)
        self.objective_combo = QComboBox()
        self.objective_combo.addItem("Minimizar (menor fitness)", "minimize")
        self.objective_combo.addItem("Maximizar (maior fitness)", "maximize")
        grid.addWidget(self.objective_combo, 0, 5)

        # Row 1: Selection, Crossover, Mutation
        grid.addWidget(QLabel("Seleção:"), 1, 0)
        self.selection_combo = QComboBox()
        self.selection_combo.addItems(["tournament", "rank", "roulette"])
        grid.addWidget(self.selection_combo, 1, 1)

        grid.addWidget(QLabel("Crossover:"), 1, 2)
        self.crossover_combo = QComboBox()
        self.crossover_combo.addItems(["1-point", "2-point", "SBX", "arithmetic"])
        grid.addWidget(self.crossover_combo, 1, 3)

        grid.addWidget(QLabel("Mutação:"), 1, 4)
        self.mutation_combo = QComboBox()
        self.mutation_combo.addItems(["polynomial", "gaussian"])
        grid.addWidget(self.mutation_combo, 1, 5)

        # Row 2: Elite mode, Elite count, Class precision
        grid.addWidget(QLabel("Elitismo:"), 2, 0)
        self.elite_combo = QComboBox()
        self.elite_combo.addItems(["local", "global"])
        grid.addWidget(self.elite_combo, 2, 1)

        grid.addWidget(QLabel("Qtd. Elite:"), 2, 2)
        self.elite_count_spin = QSpinBox()
        self.elite_count_spin.setRange(0, 500)
        self.elite_count_spin.setValue(4)
        grid.addWidget(self.elite_count_spin, 2, 3)

        grid.addWidget(QLabel("Classe / Precisão:"), 2, 4)
        self.classe_combo = QComboBox()
        self.classe_combo.addItems(["default", "Micro", "Regular"])
        self.classe_combo.setToolTip("Regular usa 6 casas decimais; Micro/default usam 4 casas decimais.")
        grid.addWidget(self.classe_combo, 2, 5)

        # Row 3: Online control, control func, mutation prob
        self.online_check = QCheckBox("Controle Online (Adaptativo)")
        self.online_check.setChecked(True)
        self.online_check.toggled.connect(self._toggle_online_fields)
        grid.addWidget(self.online_check, 3, 0, 1, 2)

        grid.addWidget(QLabel("Curva Diversidade:"), 3, 2)
        self.control_func_combo = QComboBox()
        self.control_func_combo.addItems(["inverse_sigmoidal", "sigmoidal", "linear"])
        grid.addWidget(self.control_func_combo, 3, 3)

        grid.addWidget(QLabel("Prob. Mutação:"), 3, 4)
        self.mut_prob_spin = QDoubleSpinBox()
        self.mut_prob_spin.setRange(0.0, 1.0)
        self.mut_prob_spin.setSingleStep(0.05)
        self.mut_prob_spin.setDecimals(3)
        self.mut_prob_spin.setValue(0.35)
        grid.addWidget(self.mut_prob_spin, 3, 5)

        # Row 4: Offline std_dev, offline eta, penalization list
        grid.addWidget(QLabel("Std Dev (offline):"), 4, 0)
        self.std_dev_spin = QDoubleSpinBox()
        self.std_dev_spin.setRange(0.01, 1.0)
        self.std_dev_spin.setSingleStep(0.02)
        self.std_dev_spin.setValue(0.20)
        grid.addWidget(self.std_dev_spin, 4, 1)

        grid.addWidget(QLabel("Eta (offline):"), 4, 2)
        self.eta_spin = QSpinBox()
        self.eta_spin.setRange(1, 100)
        self.eta_spin.setValue(15)
        grid.addWidget(self.eta_spin, 4, 3)

        grid.addWidget(QLabel("Penalidades:"), 4, 4)
        self.penalty_edit = QLineEdit("1000")
        self.penalty_edit.setToolTip("Valores separados por vírgula que marcam indivíduos inviáveis (ex: 1000 ou 1000, 5000).")
        grid.addWidget(self.penalty_edit, 4, 5)

        # Row 5: Parallelism, Workers, Seed
        grid.addWidget(QLabel("Paralelismo:"), 5, 0)
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("Threads (Seguro / PyInstaller)", "threads")
        self.backend_combo.addItem("Sequencial (1 núcleo)", "sequential")
        self.backend_combo.addItem("Processos (Multiprocessing)", "processes")
        grid.addWidget(self.backend_combo, 5, 1)

        grid.addWidget(QLabel("Workers (-1 = auto):"), 5, 2)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(-1, max(64, (os.cpu_count() or 8) * 2))
        self.threads_spin.setValue(-1)
        grid.addWidget(self.threads_spin, 5, 3)

        seed_box = QHBoxLayout()
        seed_box.setSpacing(6)
        self.seed_check = QCheckBox("Seed fixa:")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999999)
        self.seed_spin.setValue(42)
        self.seed_spin.setEnabled(False)
        self.seed_check.toggled.connect(self.seed_spin.setEnabled)
        seed_box.addWidget(self.seed_check)
        seed_box.addWidget(self.seed_spin, 1)
        grid.addLayout(seed_box, 5, 4, 1, 2)

        # Row 6: Auto-export checkbox
        self.auto_export_check = QCheckBox("Exportar planilha Excel automaticamente ao concluir em Results_AeroGA/")
        self.auto_export_check.setChecked(True)
        grid.addWidget(self.auto_export_check, 6, 0, 1, 6)

        for col in (1, 3, 5):
            grid.setColumnStretch(col, 1)

        layout.addLayout(grid)
        self._toggle_online_fields(True)
        return card

    def _build_action_bar(self) -> QFrame:
        bar = QFrame()
        bar.setStyleSheet(
            "background-color: #0E1729; border-top: 1px solid #1E3050;"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(24, 12, 24, 12)
        layout.setSpacing(10)

        self.save_profile_btn = QPushButton("💾 Salvar Perfil (.json)")
        self.save_profile_btn.clicked.connect(self.save_profile)

        self.load_profile_btn = QPushButton("📂 Carregar Perfil (.json)")
        self.load_profile_btn.clicked.connect(self.load_profile)

        self.start_btn = QPushButton("▶   Iniciar Otimização")
        self.start_btn.setProperty("variant", "success")
        self.start_btn.setMinimumHeight(40)
        self.start_btn.setMinimumWidth(210)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self._on_start_clicked)

        layout.addWidget(self.save_profile_btn)
        layout.addWidget(self.load_profile_btn)
        layout.addStretch(1)
        layout.addWidget(self.start_btn)
        return bar

    def _toggle_online_fields(self, online: bool) -> None:
        self.control_func_combo.setEnabled(online)
        self.std_dev_spin.setEnabled(not online)
        self.eta_spin.setEnabled(not online)

    def _browse_fitness_file(self) -> None:
        start_dir = str(Path(self.file_edit.text()).parent) if self.file_edit.text() else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Selecionar Arquivo Python com Função Objetivo", start_dir, "Python Files (*.py)"
        )
        if path:
            self.set_fitness_file(path)

    def _browse_project_root(self) -> None:
        start_dir = self.root_edit.text() or ""
        path = QFileDialog.getExistingDirectory(self, "Selecionar Pasta Raiz do Projeto Externo", start_dir)
        if path:
            self.root_edit.setText(path)

    def _browse_site_packages(self) -> None:
        start_dir = self.site_pkg_edit.text() or ""
        path = QFileDialog.getExistingDirectory(
            self, "Selecionar Pasta do venv ou site-packages Externo", start_dir
        )
        if path:
            self.site_pkg_edit.setText(path)

    def _load_default_benchmarks(self) -> None:
        default_fitness = get_resource_path("fitness.py")
        if default_fitness.exists():
            self.set_fitness_file(str(default_fitness))
        else:
            QMessageBox.warning(self, "Arquivo não encontrado", f"Não foi possível localizar {default_fitness}.")

    def set_fitness_file(self, path: str, preferred_function: str | None = None) -> None:
        self.file_edit.setText(path)
        p = Path(path)
        if p.exists():
            self.root_edit.setText(str(p.parent))
        self.reload_functions(preferred_function=preferred_function)

    def reload_functions(self, _checked: bool = False, preferred_function: str | None = None) -> None:
        file_path = self.file_edit.text().strip()
        prev_choice = preferred_function or self.function_combo.currentText()
        self.function_combo.clear()
        self._discovered_functions.clear()
        self.doc_preview.clear()

        if not file_path:
            return
        try:
            infos = discover_functions(file_path)
            if not infos:
                self.doc_preview.setPlainText("Nenhuma função pública de topo (def ...) foi encontrada neste arquivo.")
                return
            for info in infos:
                self._discovered_functions[info.name] = info
                self.function_combo.addItem(info.name)

            if prev_choice and self.function_combo.findText(prev_choice) >= 0:
                self.function_combo.setCurrentText(prev_choice)
            else:
                self._on_function_selected(self.function_combo.currentText())
        except Exception as exc:
            self.doc_preview.setPlainText(f"Erro ao ler arquivo: {exc}")

    def _on_function_selected(self, fn_name: str) -> None:
        info = self._discovered_functions.get(fn_name)
        if not info:
            self.doc_preview.clear()
            return
        doc = info.docstring or "(Sem docstring documentada)"
        self.doc_preview.setPlainText(f"def {info.signature}:\n{doc}")

    def _parse_penalties(self) -> list[float]:
        raw = self.penalty_edit.text().strip()
        if not raw:
            return []
        vals: list[float] = []
        for token in raw.replace(";", ",").split(","):
            t = token.strip()
            if t:
                vals.append(float(t))
        return vals

    def build_config(self) -> OptimizationConfig:
        fitness_file = self.file_edit.text().strip()
        if not fitness_file or not Path(fitness_file).exists():
            raise ValueError("Selecione um arquivo Python (.py) válido com a função objetivo.")

        fn_name = self.function_combo.currentText().strip()
        if not fn_name:
            raise ValueError("Selecione uma função objetivo na lista de funções detectadas.")

        var_names, min_values, max_values, var_types = self.vars_table.get_variables()
        penalties = self._parse_penalties()

        return OptimizationConfig(
            fitness_file=fitness_file,
            function_name=fn_name,
            project_root=self.root_edit.text().strip(),
            extra_site_packages=self.site_pkg_edit.text().strip(),
            var_names=var_names,
            min_values=min_values,
            max_values=max_values,
            var_types=var_types,
            population_size=self.pop_spin.value(),
            num_generations=self.gen_spin.value(),
            selection=self.selection_combo.currentText(),
            crossover=self.crossover_combo.currentText(),
            mutation=self.mutation_combo.currentText(),
            elite=self.elite_combo.currentText(),
            elite_count=self.elite_count_spin.value(),
            online_control=self.online_check.isChecked(),
            control_func=self.control_func_combo.currentText(),
            mutation_prob=self.mut_prob_spin.value(),
            std_dev_offline=self.std_dev_spin.value(),
            eta_offline=self.eta_spin.value(),
            penalization_list=penalties,
            classe=self.classe_combo.currentText(),
            objective=self.objective_combo.currentData() or "minimize",
            n_threads=self.threads_spin.value(),
            parallel_backend=self.backend_combo.currentData() or "threads",
            seed=self.seed_spin.value() if self.seed_check.isChecked() else None,
            auto_export=self.auto_export_check.isChecked(),
        )

    def apply_config(self, cfg: OptimizationConfig) -> None:
        if cfg.fitness_file:
            self.set_fitness_file(cfg.fitness_file, preferred_function=cfg.function_name)
        if cfg.project_root:
            self.root_edit.setText(cfg.project_root)
        self.site_pkg_edit.setText(cfg.extra_site_packages or "")
        if cfg.var_names and cfg.min_values and cfg.max_values:
            self.vars_table.set_variables(cfg.var_names, cfg.min_values, cfg.max_values, cfg.var_types)

        self.pop_spin.setValue(int(cfg.population_size))
        self.gen_spin.setValue(int(cfg.num_generations))
        self.selection_combo.setCurrentText(cfg.selection)
        self.crossover_combo.setCurrentText(cfg.crossover)
        self.mutation_combo.setCurrentText(cfg.mutation)
        self.elite_combo.setCurrentText(cfg.elite)
        self.elite_count_spin.setValue(int(cfg.elite_count))
        self.online_check.setChecked(bool(cfg.online_control))
        self.control_func_combo.setCurrentText(cfg.control_func)
        self.mut_prob_spin.setValue(float(cfg.mutation_prob))
        self.std_dev_spin.setValue(float(cfg.std_dev_offline))
        self.eta_spin.setValue(int(cfg.eta_offline))
        self.penalty_edit.setText(", ".join(str(p) for p in cfg.penalization_list))
        self.classe_combo.setCurrentText(cfg.classe)

        obj_idx = self.objective_combo.findData(cfg.objective)
        if obj_idx >= 0:
            self.objective_combo.setCurrentIndex(obj_idx)
        bk_idx = self.backend_combo.findData(cfg.parallel_backend)
        if bk_idx >= 0:
            self.backend_combo.setCurrentIndex(bk_idx)
        self.threads_spin.setValue(int(cfg.n_threads))

        self.seed_check.setChecked(cfg.seed is not None)
        if cfg.seed is not None:
            self.seed_spin.setValue(int(cfg.seed))
        self.auto_export_check.setChecked(bool(cfg.auto_export))

    def _on_start_clicked(self) -> None:
        try:
            cfg = self.build_config()
        except Exception as exc:
            QMessageBox.warning(self, "Configuração Inválida", str(exc))
            return
        self.start_requested.emit(cfg)

    def _run_dry_test(self) -> None:
        try:
            cfg = self.build_config()
        except Exception as exc:
            QMessageBox.warning(self, "Configuração Inválida", str(exc))
            return

        self.dry_run_btn.setEnabled(False)
        self.dry_run_btn.setText("Testando...")
        self._dry_worker = DryRunWorker(cfg, parent=self)
        self._dry_worker.dry_run_finished.connect(self._on_dry_run_ok)
        self._dry_worker.error_occurred.connect(self._on_dry_run_error)
        self._dry_worker.start()

    def _on_dry_run_ok(self, res: dict) -> None:
        self.dry_run_btn.setEnabled(True)
        self.dry_run_btn.setText("🧪 Testar (Dry Run)")
        est_sec = res["estimated_total_sec"]
        est_str = f"{est_sec:.1f} s" if est_sec < 60 else f"{est_sec / 60.0:.1f} min"
        status = "Válido (finito)" if res["is_finite"] else "ATENÇÃO: valor não finito!"
        QMessageBox.information(
            self,
            "Validação Pré-Voo (Dry Run) Concluída",
            f"Função validada com sucesso!\n\n"
            f"• Indivíduo de teste (ponto médio): {res['test_individual']}\n"
            f"• Fitness retornado: {res['fitness']:.6g} ({status})\n"
            f"• Tempo por avaliação: {res['elapsed_sec'] * 1000:.2f} ms\n"
            f"• Avaliações totais previstas: {res['total_evals']}\n"
            f"• Estimativa de tempo total: ~{est_str}",
        )

    def _on_dry_run_error(self, err: str) -> None:
        self.dry_run_btn.setEnabled(True)
        self.dry_run_btn.setText("🧪 Testar (Dry Run)")
        QMessageBox.critical(self, "Erro no Dry Run", f"Falha ao executar a função objetivo:\n\n{err}")

    def save_profile(self) -> None:
        try:
            cfg = self.build_config()
        except Exception as exc:
            QMessageBox.warning(self, "Erro ao Salvar", str(exc))
            return

        default_dir = str(get_output_dir("Profiles"))
        path, _ = QFileDialog.getSaveFileName(
            self, "Salvar Perfil de Otimização", str(Path(default_dir) / "perfil_aeroga.json"), "JSON (*.json)"
        )
        if not path:
            return
        Path(path).write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        QMessageBox.information(self, "Perfil Salvo", f"Configuração salva em:\n{path}")

    def load_profile(self) -> None:
        default_dir = str(get_output_dir("Profiles"))
        path, _ = QFileDialog.getOpenFileName(
            self, "Carregar Perfil de Otimização", default_dir, "JSON (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            cfg = OptimizationConfig.from_dict(data)
            self.apply_config(cfg)
        except Exception as exc:
            QMessageBox.warning(self, "Erro ao Carregar Perfil", f"Não foi possível ler o perfil:\n{exc}")

    def set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.dry_run_btn.setEnabled(not running)
