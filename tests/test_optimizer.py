"""Integration tests for AeroGA.optimize, fitness.py benchmarks, exports, and sensitivity."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

import fitness as bench
from AeroGA.AeroGA import optimize
from AeroGA.Utilities.PostProcessing import (
    export_results,
    load_results_file,
    out_to_dataframe,
    sensibility,
)


@pytest.mark.parametrize(
    "fn,lb,ub",
    [
        (bench.sphere, [-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]),
        (bench.rastrigin, [-5.12, -5.12], [5.12, 5.12]),
        (bench.rosenbrock, [-2.0, -2.0], [2.0, 2.0]),
        (bench.ackley, [-5.0, -5.0], [5.0, 5.0]),
        (bench.griewank, [-10.0, -10.0], [10.0, 10.0]),
        (bench.schwefel, [-500.0, -500.0], [500.0, 500.0]),
        (bench.aero_wing_demo, [1.2, 0.2, 0.4, 0.0, 0], [2.4, 0.45, 1.0, 6.0, 4]),
    ],
)
def test_optimize_all_fitness_benchmarks(fn, lb, ub):
    events: list[dict] = []
    out = optimize(
        selection="tournament",
        crossover="SBX",
        mutation="polynomial",
        n_threads=1,
        min_values=lb,
        max_values=ub,
        population_size=12,
        num_generations=6,
        elite_count=2,
        elite="local",
        Online_control=True,
        fitness_fn=fn,
        seed=42,
        auto_export=False,
        on_generation=events.append,
        raise_on_error=True,
    )
    assert out is not None
    assert len(events) == 6
    vg = out["values_gen"]
    assert len(vg["best_fit"]) == 6
    assert len(vg["avg_fit"]) == 6
    assert len(vg["metrics"]) == 6
    assert out["best_global"]["fit"] is not None


def test_optimize_maximize_mode_and_seed_reproducibility():
    def parabola_max(x):
        return 10.0 - (x[0] - 2.0) ** 2 - (x[1] + 1.0) ** 2

    kwargs = dict(
        min_values=[-5.0, -5.0],
        max_values=[5.0, 5.0],
        population_size=16,
        num_generations=12,
        fitness_fn=parabola_max,
        objective="maximize",
        penalization_list=[-1000],
        seed=123,
        auto_export=False,
        n_threads=1,
        raise_on_error=True,
    )
    out1 = optimize(**kwargs)
    out2 = optimize(**kwargs)
    assert out1["best_global"]["fit"] == pytest.approx(out2["best_global"]["fit"])
    assert out1["best_global"]["fit"] > 5.0


def test_optimize_graceful_early_stop():
    stop_event = threading.Event()
    seen = []

    def cb(payload):
        seen.append(payload["generation"])
        if payload["generation"] >= 3:
            stop_event.set()

    out = optimize(
        min_values=[-5.0, -5.0],
        max_values=[5.0, 5.0],
        population_size=10,
        num_generations=20,
        fitness_fn=bench.sphere,
        n_threads=1,
        auto_export=False,
        on_generation=cb,
        stop_event=stop_event,
        raise_on_error=True,
    )
    assert out is not None
    assert out["stopped_early"] is True
    assert seen == [1, 2, 3]
    assert len(out["values_gen"]["best_fit"]) == 3


def test_exports_and_sensitivity(tmp_path: Path):
    out = optimize(
        min_values=[-5.0, -5.0],
        max_values=[5.0, 5.0],
        var_names=["x1", "x2"],
        population_size=12,
        num_generations=5,
        fitness_fn=bench.sphere,
        n_threads=1,
        auto_export=False,
        seed=7,
        raise_on_error=True,
    )

    df = out_to_dataframe(out)
    assert {"x1", "x2", "gen", "fit", "Score", "valid"}.issubset(df.columns)

    csv_path = export_results(out, tmp_path / "res.csv")
    xlsx_path = export_results(out, tmp_path / "res.xlsx")
    json_path = export_results(out, tmp_path / "res.json")
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 0
    assert json_path.exists() and json_path.stat().st_size > 0

    reloaded = load_results_file(xlsx_path)
    assert len(reloaded) == len(df)

    sens_df = sensibility(
        individual=out["best_global"]["ind"],
        fitness_fn=bench.sphere,
        increment=2.5,
        min_values=[-5.0, -5.0],
        max_values=[5.0, 5.0],
        var_names=["x1", "x2"],
        save_excel=False,
    )
    assert not sens_df.empty
    assert set(sens_df["var_name"].unique()) == {"x1", "x2"}
