"""Tests for AST function discovery and external project loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from AeroGA.Utilities.external_loader import (
    discover_functions,
    external_project_context,
    load_external_function,
    run_dry_test,
)
from AeroGA.Utilities.paths import get_resource_path


def test_discover_functions_on_bundled_fitness_py():
    fitness_file = get_resource_path("fitness.py")
    infos = discover_functions(fitness_file)
    names = [info.name for info in infos]

    for expected in ("sphere", "rastrigin", "rosenbrock", "ackley", "griewank", "schwefel", "aero_wing_demo"):
        assert expected in names

    sphere_info = next(i for i in infos if i.name == "sphere")
    assert "sphere(" in sphere_info.signature
    assert "unimodal" in sphere_info.docstring.lower()


def test_load_external_project_with_submodules_and_local_data_file(tmp_path: Path):
    """Simulate an external AeroDesign MDO project outside AeroGA's directory."""
    proj = tmp_path / "ExternalMDOProject"
    pkg = proj / "aero_pkg"
    data_dir = proj / "data"
    pkg.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    # Local data file read via relative path inside external project
    (data_dir / "polar_factor.txt").write_text("2.5", encoding="utf-8")

    # Helper submodule inside external project
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "drag_model.py").write_text(
        "def compute_drag(x):\n    return sum(v * v for v in x)\n",
        encoding="utf-8",
    )

    # Objective file importing from sibling package & reading relative file
    obj_file = pkg / "objective.py"
    obj_file.write_text(
        "from pathlib import Path\n"
        "from aero_pkg.drag_model import compute_drag\n\n"
        "def external_mdo_fitness(x):\n"
        '    """External MDO objective reading local data."""\n'
        "    factor = float(Path('data/polar_factor.txt').read_text(encoding='utf-8'))\n"
        "    return factor * compute_drag(x)\n",
        encoding="utf-8",
    )

    discovered = discover_functions(obj_file)
    assert [f.name for f in discovered] == ["external_mdo_fitness"]

    fn = load_external_function(obj_file, "external_mdo_fitness", project_root=proj)
    with external_project_context(proj, change_cwd=True):
        val = fn([2.0, 0.0])
    assert val == pytest.approx(10.0)

    # Verify dry run helper
    dry = run_dry_test(fn, min_values=[0.0, 0.0], max_values=[4.0, 0.0], project_root=proj)
    assert dry["test_individual"] == [2.0, 0.0]
    assert dry["fitness"] == pytest.approx(10.0)
    assert dry["is_finite"] is True

    # Edit external file and verify reload picks up the new implementation
    (data_dir / "polar_factor.txt").write_text("3.0", encoding="utf-8")
    obj_file.write_text(
        "from pathlib import Path\n"
        "from aero_pkg.drag_model import compute_drag\n\n"
        "def external_mdo_fitness(x):\n"
        "    factor = float(Path('data/polar_factor.txt').read_text(encoding='utf-8'))\n"
        "    return factor * compute_drag(x) + 1.0\n",
        encoding="utf-8",
    )
    fn_reloaded = load_external_function(obj_file, "external_mdo_fitness", project_root=proj, reload_project=True)
    with external_project_context(proj, change_cwd=True):
        assert fn_reloaded([2.0, 0.0]) == pytest.approx(13.0)


def test_external_site_packages_appended_so_aeroga_libs_not_shadowed(tmp_path: Path):
    """Ensure external venv site-packages never shadow AeroGA's own ABI-matched C extensions."""
    import sys

    fake_venv = tmp_path / "ext_venv"
    fake_sp = fake_venv / "Lib" / "site-packages"
    fake_sp.mkdir(parents=True)

    # Create a broken scipy stub in the external site-packages (simulating Python 3.12 ABI mismatch)
    fake_scipy = fake_sp / "scipy"
    fake_scipy.mkdir()
    (fake_scipy / "__init__.py").write_text("raise ImportError('broken ABI scipy')\n", encoding="utf-8")

    # Plus a pure-Python extra package unique to the external venv
    (fake_sp / "my_ext_pure_lib.py").write_text("FACTOR = 4.0\n", encoding="utf-8")

    proj = tmp_path / "ext_proj"
    proj.mkdir()
    obj = proj / "obj.py"
    obj.write_text(
        "from scipy.interpolate import interp1d\n"
        "import my_ext_pure_lib\n\n"
        "def fn(x):\n"
        "    f = interp1d([0.0, 10.0], [0.0, 20.0])\n"
        "    return float(f(x[0])) * my_ext_pure_lib.FACTOR\n",
        encoding="utf-8",
    )

    try:
        loaded = load_external_function(obj, "fn", project_root=proj, extra_site_packages=fake_venv)
        assert loaded([2.5]) == pytest.approx(20.0)
        assert sys.path.index(str(fake_sp.resolve())) == len(sys.path) - 1
    finally:
        if str(fake_sp.resolve()) in sys.path:
            sys.path.remove(str(fake_sp.resolve()))
        sys.modules.pop("my_ext_pure_lib", None)
