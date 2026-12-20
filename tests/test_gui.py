"""End-to-end PyQt6 + PyQtGraph GUI tests using pytest-qt."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import QMessageBox

from AeroGA.GUI.main_window import MainWindow
from AeroGA.GUI.theme import configure_pyqtgraph, get_app_stylesheet


def test_gui_full_optimization_and_analysis_flow(qtbot, monkeypatch, tmp_path: Path):
    # Prevent modal dialogs from blocking headless test execution if an unexpected error occurs
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(str(args)))

    configure_pyqtgraph()
    window = MainWindow()
    window.setStyleSheet(get_app_stylesheet())
    qtbot.addWidget(window)
    window.show()

    # 1. Verify bundled fitness.py was auto-discovered and benchmark functions are selectable
    setup = window.setup_page
    combo_items = [setup.function_combo.itemText(i) for i in range(setup.function_combo.count())]
    assert "sphere" in combo_items
    assert "rastrigin" in combo_items
    assert "aero_wing_demo" in combo_items

    # Configure a fast deterministic run on sphere
    setup.function_combo.setCurrentText("sphere")
    setup.vars_table.apply_preset("Benchmark 4D ([-5.12, 5.12])")
    setup.pop_spin.setValue(10)
    setup.gen_spin.setValue(5)
    setup.threads_spin.setValue(1)
    setup.seed_check.setChecked(True)
    setup.seed_spin.setValue(42)
    setup.auto_export_check.setChecked(False)

    cfg = setup.build_config()
    assert cfg.function_name == "sphere"
    assert len(cfg.var_names) == 4

    # 2. Launch optimization inside waitSignal so fast runs cannot race ahead
    with qtbot.waitSignal(window.optimization_finished, timeout=15000):
        window.start_optimization(cfg)
    assert not errors, f"Unexpected GUI error: {errors}"
    assert window.pages.currentIndex() == 1
    window._worker.wait(5000)

    # 3. Verify live telemetry charts collected all 5 generations
    mon = window.monitor_page
    assert len(mon._gens) == 5
    assert len(mon._best_fits) == 5
    assert len(mon._avg_fits) == 5
    assert len(mon._diversities) == 5

    # 4. Switch to Results & Analysis tab via sidebar
    window.sidebar.page_selected.emit(2)
    assert window.pages.currentIndex() == 2

    res = window.results_page
    assert res.results_table.model.rowCount() == 50  # 10 individuals x 5 generations

    # 5. Render all 4 PyQtGraph chart types + export PNG and SVG in white Report Mode
    res.tabs.setCurrentIndex(1)
    for chart_idx, ext in [(0, "png"), (1, "png"), (2, "svg"), (3, "png")]:
        res.chart_type_combo.setCurrentIndex(chart_idx)
        qtbot.wait(20)
        if chart_idx == 3:
            # Verify Parallel Coordinates supports switching end metric axis between Score and fit
            res.par_metric_axis.setCurrentIndex(0)  # Score
            qtbot.wait(10)
            res.par_metric_axis.setCurrentIndex(1)  # fit
            qtbot.wait(10)
        out_img = tmp_path / f"chart_{chart_idx}.{ext}"
        saved = res.export_current_plot(fmt=ext, file_path=str(out_img))
        assert saved is not None and saved.exists() and saved.stat().st_size > 0

    # 6. Switch to Manual tab and verify README.md is rendered and searchable
    window.sidebar.page_selected.emit(3)
    assert window.pages.currentIndex() == 3
    manual_text = window.manual_page.viewer.toPlainText()
    assert "AeroGA" in manual_text
    assert "Dry Run" in manual_text
    window.manual_page.search_input.setText("Parallel Coordinates")
    assert window.manual_page.find_text() is True

    window.close()


def test_gui_loads_external_project_file(qtbot, monkeypatch, tmp_path: Path):
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(str(args)))

    configure_pyqtgraph()
    ext_dir = tmp_path / "my_aero_project"
    ext_dir.mkdir()
    ext_file = ext_dir / "custom_mdo.py"
    ext_file.write_text(
        "def wing_objective(x):\n"
        '    """Custom external function."""\n'
        "    return sum((v - 1.0) ** 2 for v in x)\n",
        encoding="utf-8",
    )

    window = MainWindow()
    qtbot.addWidget(window)

    window.setup_page.set_fitness_file(str(ext_file))
    assert window.setup_page.function_combo.currentText() == "wing_objective"
    assert Path(window.setup_page.root_edit.text()) == ext_dir

    window.setup_page.vars_table.apply_preset("Benchmark 2D ([-5.12, 5.12])")
    window.setup_page.pop_spin.setValue(8)
    window.setup_page.gen_spin.setValue(3)
    window.setup_page.threads_spin.setValue(1)
    window.setup_page.auto_export_check.setChecked(False)

    cfg = window.setup_page.build_config()
    with qtbot.waitSignal(window.optimization_finished, timeout=15000):
        window.start_optimization(cfg)
    assert not errors, f"Unexpected GUI error: {errors}"
    window._worker.wait(5000)

    assert window.results_page.results_table.model.rowCount() == 24
    # 6. Switch to Manual tab and verify README.md is rendered and searchable
    window.sidebar.page_selected.emit(3)
    assert window.pages.currentIndex() == 3
    manual_text = window.manual_page.viewer.toPlainText()
    assert "AeroGA" in manual_text
    assert "Dry Run" in manual_text
    window.manual_page.search_input.setText("Parallel Coordinates")
    assert window.manual_page.find_text() is True

    window.close()
