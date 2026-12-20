"""Dynamic AST discovery and safe loading of external Python objective functions.

Allows AeroGA (both in Python and as a PyInstaller .exe) to inspect and import
fitness functions residing in external folders/projects with their own modules,
data files, and optional external ``venv`` / ``site-packages``.
"""

from __future__ import annotations

import ast
import atexit
import contextlib
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator


@dataclass(frozen=True)
class FunctionInfo:
    """Metadata for a top-level function discovered in a Python file."""

    name: str
    signature: str
    docstring: str
    lineno: int


def discover_functions(file_path: str | os.PathLike[str]) -> list[FunctionInfo]:
    """Statically parse ``file_path`` via AST and list public top-level functions."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Fitness file not found: {path}")

    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        source = path.read_text(encoding="latin-1")

    tree = ast.parse(source, filename=str(path))
    functions: list[FunctionInfo] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            try:
                args_str = ast.unparse(node.args)
            except Exception:
                args_str = ", ".join(arg.arg for arg in node.args.args)
            doc = ast.get_docstring(node) or ""
            functions.append(
                FunctionInfo(
                    name=node.name,
                    signature=f"{node.name}({args_str})",
                    docstring=doc.strip(),
                    lineno=node.lineno,
                )
            )

    return functions


def _ensure_sys_paths(paths: list[Path], *, prepend: bool = True) -> list[str]:
    """Add paths to ``sys.path`` if absent; prepend for project code, append for external site-packages."""
    added: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        resolved = str(p.resolve())
        if resolved in sys.path:
            # Ensure external site-packages never remain stuck ahead of our own environment
            if not prepend and sys.path.index(resolved) < max(1, len(sys.path) - 1):
                sys.path.remove(resolved)
                sys.path.append(resolved)
            continue
        if prepend:
            sys.path.insert(0, resolved)
        else:
            sys.path.append(resolved)
        added.append(resolved)
    return added


def _resolve_site_packages_paths(extra_site_packages: str | os.PathLike[str] | None) -> list[Path]:
    """Accept either a ``site-packages`` folder or a venv root and return valid paths."""
    if not extra_site_packages:
        return []
    base = Path(extra_site_packages).expanduser().resolve()
    if not base.exists():
        return []

    candidates = [
        base / "Lib" / "site-packages",  # Windows venv root
        base / "lib" / "site-packages",
    ]
    lib_dir = base / "lib"
    if lib_dir.exists():
        for child in lib_dir.glob("python*/site-packages"):
            candidates.append(child)

    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return [cand]
    return [base] if base.is_dir() else []


def _resolve_venv_python(extra_site_packages: str | os.PathLike[str] | None) -> Path | None:
    """Locate the Python executable associated with an external venv/site-packages path, if any."""
    if not extra_site_packages:
        return None
    base = Path(extra_site_packages).expanduser().resolve()
    search_roots = [base]
    # If user pointed directly to <venv>/Lib/site-packages, also check <venv>
    if base.name.lower() == "site-packages" and len(base.parents) >= 2:
        search_roots.append(base.parents[1])
        if len(base.parents) >= 3:
            search_roots.append(base.parents[2])

    for root in search_roots:
        for rel in (Path("Scripts") / "python.exe", Path("bin") / "python", Path("bin") / "python3"):
            cand = root / rel
            if cand.exists() and cand.is_file():
                return cand
    return None


@contextlib.contextmanager
def external_project_context(
    project_root: str | os.PathLike[str] | None = None,
    extra_site_packages: str | os.PathLike[str] | None = None,
    change_cwd: bool = True,
) -> Iterator[None]:
    """Context manager that prepares ``sys.path`` and working directory for an external project."""
    prev_cwd = os.getcwd()
    project_paths: list[Path] = []

    root_path: Path | None = None
    if project_root:
        root_path = Path(project_root).expanduser().resolve()
        if root_path.exists() and root_path.is_dir():
            project_paths.append(root_path)

    # Prepend user project folders; APPEND external site-packages so AeroGA's own
    # ABI-matched C-extensions (numpy, scipy, pandas) are never shadowed by another Python version.
    _ensure_sys_paths(project_paths, prepend=True)
    _ensure_sys_paths(_resolve_site_packages_paths(extra_site_packages), prepend=False)

    try:
        if change_cwd and root_path is not None and root_path.exists():
            os.chdir(root_path)
        yield
    finally:
        if change_cwd:
            try:
                os.chdir(prev_cwd)
            except OSError:
                pass


def _is_protected_module_path(mod_path: Path) -> bool:
    """Return True if ``mod_path`` belongs to stdlib, a venv, or site-packages."""
    parts_lower = {p.lower() for p in mod_path.parts}
    if "site-packages" in parts_lower or "dist-packages" in parts_lower:
        return True

    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix):
        if not prefix:
            continue
        try:
            prefix_path = Path(prefix).resolve()
            if mod_path == prefix_path or prefix_path in mod_path.parents:
                return True
        except OSError:
            continue
    return False


def _purge_project_modules(project_root: Path) -> None:
    """Unload cached user modules originating inside ``project_root`` so edits take effect."""
    root_resolved = project_root.resolve()
    to_remove: list[str] = []
    for mod_name, mod in list(sys.modules.items()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            mod_path = Path(mod_file).resolve()
            if _is_protected_module_path(mod_path):
                continue
            if mod_path == root_resolved or root_resolved in mod_path.parents:
                if not mod_name.startswith("AeroGA"):
                    to_remove.append(mod_name)
        except OSError:
            continue

    for mod_name in to_remove:
        sys.modules.pop(mod_name, None)


def _compute_package_module_name(file_path: Path, project_root: Path) -> str | None:
    """Return dotted module name if ``file_path`` resides inside a Python package under ``project_root``."""
    try:
        rel = file_path.relative_to(project_root)
    except ValueError:
        return None

    parts = list(rel.with_suffix("").parts)
    if len(parts) < 2:
        return None

    cur = project_root
    for part in parts[:-1]:
        cur = cur / part
        if not (cur / "__init__.py").exists():
            return None

    return ".".join(parts)


_SUBPROCESS_BRIDGE_CODE = r"""
import importlib.util, json, os, sys
from pathlib import Path

file_path = Path(sys.argv[1]).resolve()
fn_name = sys.argv[2]
proj_root = Path(sys.argv[3]).resolve()

for p in (str(proj_root), str(file_path.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(proj_root)

spec = importlib.util.spec_from_file_location("_aeroga_ext_bridge", str(file_path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = getattr(mod, fn_name)

sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    try:
        val = float(fn(req["x"]))
        sys.stdout.write(json.dumps({"ok": True, "val": val}) + "\n")
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
    sys.stdout.flush()
"""


class ExternalVenvFunction:
    """Persistent subprocess bridge executing a fitness function inside an external venv's Python.

    Automatically used as a fallback when an external venv has a different Python ABI
    and requires compiled C-extensions that cannot be imported directly into AeroGA's process.
    """

    def __init__(self, python_exe: Path, file_path: Path, function_name: str, project_root: Path) -> None:
        self._lock = threading.Lock()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [str(python_exe), "-u", "-c", _SUBPROCESS_BRIDGE_CODE, str(file_path), function_name, str(project_root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(project_root),
            creationflags=creationflags,
        )
        ready_line = self._proc.stdout.readline() if self._proc.stdout else ""
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else "Unknown error"
            self.close()
            raise ImportError(
                f"External venv bridge ({python_exe}) failed to load '{function_name}':\n{err}"
            )
        atexit.register(self.close)

    def __call__(self, x: list) -> float:
        with self._lock:
            if self._proc.poll() is not None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("External venv worker process terminated unexpectedly.")
            self._proc.stdin.write(json.dumps({"x": list(x)}) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline()
            if not resp_line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"External venv worker returned no output: {err}")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", "Unknown error in external fitness function"))
            return float(resp["val"])

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()


def load_external_function(
    file_path: str | os.PathLike[str],
    function_name: str,
    project_root: str | os.PathLike[str] | None = None,
    extra_site_packages: str | os.PathLike[str] | None = None,
    reload_project: bool = True,
) -> Callable:
    """Import ``function_name`` from an external Python file with full project support."""
    target_file = Path(file_path).expanduser().resolve()
    if not target_file.exists():
        raise FileNotFoundError(f"Fitness file not found: {target_file}")

    root = Path(project_root).expanduser().resolve() if project_root else target_file.parent
    if not root.exists():
        raise FileNotFoundError(f"Project root directory not found: {root}")

    _ensure_sys_paths([root, target_file.parent], prepend=True)
    _ensure_sys_paths(_resolve_site_packages_paths(extra_site_packages), prepend=False)

    if reload_project:
        _purge_project_modules(root)
        if target_file.parent != root:
            _purge_project_modules(target_file.parent)

    importlib.invalidate_caches()

    try:
        with external_project_context(root, extra_site_packages, change_cwd=True):
            pkg_mod_name = _compute_package_module_name(target_file, root)
            if pkg_mod_name:
                module = importlib.import_module(pkg_mod_name)
            else:
                digest = hashlib.sha1(str(target_file).encode("utf-8")).hexdigest()[:10]
                module_name = f"_aeroga_ext_{target_file.stem}_{digest}"
                sys.modules.pop(module_name, None)
                spec = importlib.util.spec_from_file_location(module_name, str(target_file))
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not create module spec for {target_file}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
    except ImportError:
        # If in-process import failed (e.g., C-extension compiled for a different Python version
        # in the external venv), transparently fall back to running inside that venv's Python!
        venv_py = _resolve_venv_python(extra_site_packages)
        if venv_py is not None:
            return ExternalVenvFunction(venv_py, target_file, function_name, root)
        raise

    fn = getattr(module, function_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(
            f"Callable function '{function_name}' not found in '{target_file.name}'."
        )

    return fn


def run_dry_test(
    fitness_fn: Callable,
    min_values: list,
    max_values: list,
    project_root: str | os.PathLike[str] | None = None,
    extra_site_packages: str | os.PathLike[str] | None = None,
    population_size: int = 100,
    num_generations: int = 100,
    n_threads: int = 1,
) -> dict:
    """Evaluate a single midpoint individual to validate ``fitness_fn`` and estimate runtime."""
    test_ind = []
    for lo, hi in zip(min_values, max_values):
        mid = 0.5 * (lo + hi)
        if isinstance(lo, int) and isinstance(hi, int):
            test_ind.append(int(round(mid)))
        else:
            test_ind.append(round(float(mid), 6))

    with external_project_context(project_root, extra_site_packages, change_cwd=True):
        t0 = time.perf_counter()
        raw_result = fitness_fn(test_ind)
        elapsed = time.perf_counter() - t0

    fitness_val = float(raw_result)
    is_finite = math.isfinite(fitness_val)
    workers = max(1, int(n_threads) if n_threads and n_threads > 0 else (os.cpu_count() or 1))
    total_evals = int(population_size) * (int(num_generations) + 1)
    est_total_sec = (elapsed * total_evals) / workers

    return {
        "test_individual": test_ind,
        "fitness": fitness_val,
        "is_finite": is_finite,
        "elapsed_sec": elapsed,
        "estimated_total_sec": est_total_sec,
        "total_evals": total_evals,
    }
