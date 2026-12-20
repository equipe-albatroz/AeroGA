"""Functions dedicated to the genetic algorithm's selection operators."""

from __future__ import annotations

import random
from bisect import bisect_left


def apply_selection_operator(selection: str, population: list, fitness_values: list) -> tuple[list, list]:
    """Select two parent individuals according to the configured selection operator."""
    if selection == "tournament":
        return tournament_selection(population, fitness_values, tournament_size=3)
    elif selection == "rank":
        return rank_selection(population, fitness_values)
    elif selection == "roulette":
        return roulette_selection(population, fitness_values)
    else:
        raise ValueError(
            f"Unknown selection operator '{selection}'. "
            "Expected one of: 'tournament', 'rank', 'roulette'."
        )


def tournament_selection(
    population: list, fitness_values: list, tournament_size: int = 3
) -> tuple[list, list]:
    """Select two parents using tournament selection (lower fitness is better)."""
    k = max(1, min(tournament_size, len(population)))
    paired = list(zip(population, fitness_values))

    def select_one() -> list:
        tournament = random.sample(paired, k)
        return list(min(tournament, key=lambda x: x[1])[0])

    return select_one(), select_one()


def roulette_selection(population: list, fitness_values: list) -> tuple[list, list]:
    """Select two parents using fitness-proportionate roulette (lower fitness is better).

    Uses positive shifting so zero, negative, or identical fitness values are handled cleanly.
    """
    max_fit = max(fitness_values)
    min_fit = min(fitness_values)
    spread = max_fit - min_fit
    eps = max(1e-6, spread * 0.05)

    # Larger weight for smaller fitness
    weights = [(max_fit - f) + eps for f in fitness_values]
    total = sum(weights)
    if total <= 0:
        weights = [1.0] * len(population)

    parent1 = list(random.choices(population, weights=weights, k=1)[0])
    parent2 = list(random.choices(population, weights=weights, k=1)[0])
    return parent1, parent2


def rank_selection(population: list, fitness_values: list) -> tuple[list, list]:
    """Select two parents using linear rank selection (lower fitness is better)."""
    n = len(population)
    sorted_pop_fit = sorted(zip(population, fitness_values), key=lambda x: x[1])
    sorted_population = [ind for ind, _ in sorted_pop_fit]

    fitness_ranks = list(range(n, 0, -1))
    total_rank = sum(fitness_ranks)

    cumulative_prob: list[float] = []
    acc = 0.0
    for r in fitness_ranks:
        acc += r / total_rank
        cumulative_prob.append(acc)
    cumulative_prob[-1] = 1.0

    idx1 = min(bisect_left(cumulative_prob, random.random()), n - 1)
    idx2 = min(bisect_left(cumulative_prob, random.random()), n - 1)
    return list(sorted_population[idx1]), list(sorted_population[idx2])
