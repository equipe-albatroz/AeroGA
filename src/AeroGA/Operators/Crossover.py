"""Functions dedicated to the genetic algorithm's crossover operators."""

from __future__ import annotations

import random


def apply_crossover_operator(
    crossover: str,
    new_population: list,
    parent1: list,
    parent2: list,
    num_generations: int,
    generation: int,
    CXPB_LIST: list,
) -> list:
    """Apply the chosen crossover operator and append two offspring to ``new_population``."""
    num_vars = len(parent1)
    cxpb = CXPB_LIST[generation] if generation < len(CXPB_LIST) else 1.0
    do_cx = random.uniform(0.0, 1.0) <= cxpb

    if not do_cx:
        new_population.append(list(parent1))
        new_population.append(list(parent2))
        return new_population

    if crossover == "arithmetic":
        offspring1, offspring2 = arithmetic_crossover(
            parent1, parent2, [0.0] * num_vars, [1.0] * num_vars, alpha=0.05
        )
    elif crossover == "SBX":
        offspring1, offspring2 = SBX_crossover(
            parent1, parent2, [0.0] * num_vars, [1.0] * num_vars, eta=0.5
        )
    elif crossover == "1-point":
        offspring1, offspring2 = crossover_1pt(parent1, parent2)
    elif crossover == "2-point":
        offspring1, offspring2 = crossover_2pt(parent1, parent2)
    else:
        raise ValueError(
            f"Unknown crossover operator '{crossover}'. "
            "Expected one of: '1-point', '2-point', 'SBX', 'arithmetic'."
        )

    new_population.append(offspring1)
    new_population.append(offspring2)
    return new_population


def arithmetic_crossover(
    parent1: list,
    parent2: list,
    min_values: list | None = None,
    max_values: list | None = None,
    alpha: float = 0.05,
) -> tuple[list, list]:
    """Apply arithmetic crossover to produce two offspring."""
    n = len(parent1)
    mins = min_values if min_values is not None else [0.0] * n
    maxs = max_values if max_values is not None else [1.0] * n

    offspring1: list[float] = []
    offspring2: list[float] = []

    for i in range(n):
        v1 = round(alpha * parent1[i] + (1.0 - alpha) * parent2[i], 4)
        v2 = round(alpha * parent2[i] + (1.0 - alpha) * parent1[i], 4)
        offspring1.append(min(max(v1, mins[i]), maxs[i]))
        offspring2.append(min(max(v2, mins[i]), maxs[i]))

    return offspring1, offspring2


def SBX_crossover(
    parent1: list,
    parent2: list,
    min_values: list | None = None,
    max_values: list | None = None,
    eta: float = 20.0,
) -> tuple[list, list]:
    """Apply Simulated Binary Crossover (SBX) to produce two offspring."""
    n = len(parent1)
    mins = min_values if min_values is not None else [0.0] * n
    maxs = max_values if max_values is not None else [1.0] * n

    u = random.uniform(0.0, 1.0)
    if u <= 0.5:
        beta = (2.0 * u) ** (1.0 / (eta + 1.0))
    else:
        beta = (1.0 / max(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (eta + 1.0))

    offspring1: list[float] = []
    offspring2: list[float] = []

    for i in range(n):
        child1 = 0.5 * ((1.0 + beta) * parent1[i] + (1.0 - beta) * parent2[i])
        child2 = 0.5 * ((1.0 - beta) * parent1[i] + (1.0 + beta) * parent2[i])

        child1 = max(mins[i], min(child1, maxs[i]))
        child2 = max(mins[i], min(child2, maxs[i]))

        offspring1.append(round(child1, 4))
        offspring2.append(round(child2, 4))

    return offspring1, offspring2


def crossover_1pt(parent1: list, parent2: list) -> tuple[list, list]:
    """Apply 1-point crossover to produce two offspring without mutating parents."""
    n = len(parent1)
    if n < 2:
        return list(parent1), list(parent2)
    cxpoint = random.randint(1, n - 1)
    offspring1 = list(parent1[:cxpoint]) + list(parent2[cxpoint:])
    offspring2 = list(parent2[:cxpoint]) + list(parent1[cxpoint:])
    return offspring1, offspring2


def crossover_2pt(parent1: list, parent2: list) -> tuple[list, list]:
    """Apply 2-point crossover to produce two offspring without mutating parents."""
    size = len(parent1)
    offspring1 = list(parent1)
    offspring2 = list(parent2)
    if size < 2:
        return offspring1, offspring2
    cxpoint1, cxpoint2 = sorted(random.sample(range(size), 2))
    offspring1[cxpoint1:cxpoint2], offspring2[cxpoint1:cxpoint2] = (
        offspring2[cxpoint1:cxpoint2],
        offspring1[cxpoint1:cxpoint2],
    )
    return offspring1, offspring2
