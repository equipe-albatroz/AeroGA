"""Background Qt workers and configuration schema for running AeroGA without freezing the UI."""

from __future__ import annotations

import threading
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

from AeroGA.AeroGA import optimize
from AeroGA.Utilities.external_loader import (
    external_project_context,
    load_external_function,
    run_dry_test,
)
from AeroGA.Utilities.PostProcessing import sensibility


@dataclass
class OptimizationConfig:
    """Complete serializable configuration for an AeroGA optimization run."""

    fitness_file: str
    function_name: str
    project_root: str = ""
    extra_site_packages: str = ""
    var_names: list[str] = field(default_factory=list)
    min_values: list[float | int] = field(default_factory=list)
    max_values: list[float | int] = field(default_factory=list)
    var_types: list[str] = field(default_factory=list)  # "float" or "int"
    population_size: int = 50
    num_generations: int = 50
    selection: str = "tournament"
    crossover: str = "1-point"
    mutation: str = "polynomial"
    elite: str = "local"
    elite_count: int = 5
    online_control: bool = True
    control_func: str = "inverse_sigmoidal"
    mutation_prob: float = 0.35
    std_dev_offline: float = 0.2
    eta_offline: int = 15
    penalization_list: list[float] = field(default_factory=lambda: [1000.0])
    classe: str = "default"
    objective: str = "minimize"
    n_threads: int = -1
    parallel_backend: str = "threads"
    seed: int | None = None
    auto_export: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizationConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class OptimizationWorker(QThread):
    """Executes ``AeroGA.optimize`` on a background thread and streams per-generation updates."""

    generation_updated = pyqtSignal(dict)
    finished_optimization = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)
    status_changed = pyqtSignal(str)

    def __init__(self, config: OptimizationConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        self.status_changed.emit("Parando após a geração atual...")

    def toggle_pause(self) -> bool:
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.status_changed.emit("Otimizando...")
            return False
        else:
            self._pause_event.set()
            self.status_changed.emit("Pausado")
            return True

    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def run(self) -> None:
        cfg = self.config
        try:
            self.status_changed.emit("Carregando função objetivo...")
            fitness_fn = load_external_function(
                file_path=cfg.fitness_file,
                function_name=cfg.function_name,
                project_root=cfg.project_root or None,
                extra_site_packages=cfg.extra_site_packages or None,
                reload_project=True,
            )

            self.status_changed.emit("Otimizando...")

            def _on_gen(payload: dict) -> None:
                self.generation_updated.emit(payload)

            with external_project_context(
                project_root=cfg.project_root or None,
                extra_site_packages=cfg.extra_site_packages or None,
                change_cwd=True,
            ):
                out = optimize(
                    selection=cfg.selection,
                    crossover=cfg.crossover,
                    mutation=cfg.mutation,
                    n_threads=cfg.n_threads,
                    min_values=cfg.min_values,
                    max_values=cfg.max_values,
                    population_size=cfg.population_size,
                    num_generations=cfg.num_generations,
                    var_names=cfg.var_names,
                    classe=cfg.classe,
                    elite_count=cfg.elite_count,
                    elite=cfg.elite,
                    Online_control=cfg.online_control,
                    control_func=cfg.control_func,
                    mutation_prob=cfg.mutation_prob,
                    std_dev_offline=cfg.std_dev_offline,
                    eta_offline=cfg.eta_offline,
                    penalization_list=cfg.penalization_list,
                    fitness_fn=fitness_fn,
                    objective=cfg.objective,
                    seed=cfg.seed,
                    parallel_backend=cfg.parallel_backend,
                    auto_export=cfg.auto_export,
                    on_generation=_on_gen,
                    stop_event=self._stop_event,
                    pause_event=self._pause_event,
                    raise_on_error=True,
                )

            if out is None:
                self.error_occurred.emit("A otimização terminou sem retornar resultados.")
                return

            out["config"] = cfg.to_dict()
            self.finished_optimization.emit(out)

        except Exception as exc:
            tb = traceback.format_exc()
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}\n\n{tb}")
        finally:
            if "fitness_fn" in locals() and hasattr(fitness_fn, "close"):
                try:
                    fitness_fn.close()
                except Exception:
                    pass


class DryRunWorker(QThread):
    """Validates an external fitness function on 1 midpoint individual in the background."""

    dry_run_finished = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, config: OptimizationConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config

    def run(self) -> None:
        cfg = self.config
        try:
            fn = load_external_function(
                file_path=cfg.fitness_file,
                function_name=cfg.function_name,
                project_root=cfg.project_root or None,
                extra_site_packages=cfg.extra_site_packages or None,
                reload_project=True,
            )
            result = run_dry_test(
                fitness_fn=fn,
                min_values=cfg.min_values,
                max_values=cfg.max_values,
                project_root=cfg.project_root or None,
                extra_site_packages=cfg.extra_site_packages or None,
                population_size=cfg.population_size,
                num_generations=cfg.num_generations,
                n_threads=cfg.n_threads,
            )
            self.dry_run_finished.emit(result)
        except Exception as exc:
            tb = traceback.format_exc()
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}\n\n{tb}")
        finally:
            if "fn" in locals() and hasattr(fn, "close"):
                try:
                    fn.close()
                except Exception:
                    pass


class SensitivityWorker(QThread):
    """Runs one-at-a-time sensitivity analysis around the best individual."""

    sensitivity_finished = pyqtSignal(object)  # pandas.DataFrame
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        config: OptimizationConfig,
        best_individual: list,
        steps_per_var: int = 12,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.best_individual = list(best_individual)
        self.steps_per_var = max(3, int(steps_per_var))

    def run(self) -> None:
        cfg = self.config
        try:
            fn = load_external_function(
                file_path=cfg.fitness_file,
                function_name=cfg.function_name,
                project_root=cfg.project_root or None,
                extra_site_packages=cfg.extra_site_packages or None,
                reload_project=False,
            )
            increments: list[float] = []
            for lo, hi in zip(cfg.min_values, cfg.max_values):
                span = hi - lo
                if span <= 0:
                    increments.append(0.0)
                elif isinstance(lo, int) and isinstance(hi, int):
                    increments.append(max(1, int(round(span / self.steps_per_var))))
                else:
                    increments.append(float(span) / self.steps_per_var)

            with external_project_context(
                project_root=cfg.project_root or None,
                extra_site_packages=cfg.extra_site_packages or None,
                change_cwd=True,
            ):
                df = sensibility(
                    individual=self.best_individual,
                    fitness_fn=fn,
                    increment=increments,
                    min_values=cfg.min_values,
                    max_values=cfg.max_values,
                    var_names=cfg.var_names,
                    save_excel=False,
                )
            self.sensitivity_finished.emit(df)
        except Exception as exc:
            tb = traceback.format_exc()
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}\n\n{tb}")
        finally:
            if "fn" in locals() and hasattr(fn, "close"):
                try:
                    fn.close()
                except Exception:
                    pass
