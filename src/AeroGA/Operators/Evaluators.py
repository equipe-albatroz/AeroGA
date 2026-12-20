"""Functions dedicated to calculating the fitness of individuals in the population."""

from __future__ import annotations

from typing import Callable

from joblib import Parallel, delayed

from AeroGA.Utilities.paths import is_frozen


def evaluate(
    population: list,
    history: dict,
    fitness_fn: Callable,
    num_processes: int = 1,
    parallel_backend: str = "threads",
) -> list[float]:
    """Evaluate the fitness of every individual in ``population``.

    Parameters
    ----------
    population : list
        List of denormalized individuals.
    history : dict
        Optimization history dictionary (retained for API compatibility).
    fitness_fn : Callable
        Objective function accepting an individual list and returning a float.
    num_processes : int
        Number of workers. Values <= 1 run sequentially without joblib overhead.
    parallel_backend : str
        ``"threads"`` (PyInstaller-safe & compatible with dynamically loaded external
        projects), ``"processes"`` (loky multiprocessing), or ``"sequential"``.
    """
    if fitness_fn is None:
        raise ValueError("fitness_fn must be provided.")

    if parallel_backend == "sequential" or num_processes in (0, 1):
        return [float(fitness_fn(ind)) for ind in population]

    # When frozen with PyInstaller, loky subprocesses cannot pickle dynamically
    # loaded external modules reliably; default safely to threads.
    effective_backend = parallel_backend
    if effective_backend == "processes" and is_frozen():
        effective_backend = "threads"

    if effective_backend == "threads":
        results = Parallel(n_jobs=num_processes, prefer="threads")(
            delayed(fitness_fn)(ind) for ind in population
        )
        return [float(x) for x in results]

    try:
        results = Parallel(n_jobs=num_processes)(
            delayed(fitness_fn)(ind) for ind in population
        )
        return [float(x) for x in results]
    except Exception:
        # Graceful fallback to threads if an external dynamic function is not picklable
        results = Parallel(n_jobs=num_processes, prefer="threads")(
            delayed(fitness_fn)(ind) for ind in population
        )
        return [float(x) for x in results]
