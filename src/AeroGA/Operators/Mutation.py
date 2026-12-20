"""Functions dedicated to the genetic algorithm's mutation operators and online control."""

from __future__ import annotations

import math
import random

import numpy as np


def gaussian_mutation(
    individual: list, min_values: list, max_values: list, std_dev: float
) -> list[float]:
    """Perform gaussian mutation on a normalized individual."""
    mutated_genes: list[float] = []
    for i in range(len(individual)):
        if max_values[i] == min_values[i]:
            mutated_genes.append(float(min_values[i]))
            continue
        mutated = random.gauss(float(individual[i]), float(std_dev))
        mutated = min(max(mutated, float(min_values[i])), float(max_values[i]))
        mutated_genes.append(round(mutated, 4))
    return mutated_genes


def polynomial_mutation(
    individual: list, min_values: list, max_values: list, eta: float
) -> list[float]:
    """Perform polynomial mutation on an individual with relative adjustments."""
    mutated_genes: list[float] = []
    eta_val = max(0.1, float(eta))

    for i in range(len(individual)):
        lo = float(min_values[i])
        hi = float(max_values[i])
        if hi == lo:
            mutated_genes.append(lo)
            continue

        val = min(max(float(individual[i]), lo), hi)
        probability = (val - lo) / (hi - lo)

        if 0.0 <= probability < 0.5:
            base = max(0.0, 2.0 * probability)
            delta = base ** (1.0 + eta_val + random.uniform(0.0, 1.0)) - 1.0
        else:
            base = max(0.0, 2.0 * (hi - val) / (hi - lo))
            delta = 1.0 - base ** (1.0 + eta_val + random.uniform(0.0, 1.0))

        mutated_gene = round(max(lo, min(val + delta, hi)), 4)
        mutated_genes.append(mutated_gene)

    return mutated_genes


def online_parameter(online_control: bool, num_generations: int, mutation_prob: float):
    """Calculate mutation and crossover probability schedules per generation."""
    crossover_prob = 1.0
    n_gens = max(1, int(num_generations))

    if online_control and n_gens > 1:
        line_x = np.linspace(start=1.0, stop=50.0, num=n_gens)
        denom = np.log10(line_x[-1]) - np.log10(line_x[0])
        MUTPB_LIST = (-(np.log10(line_x) - np.log10(line_x[0])) / denom + 1.0) * mutation_prob
        CXPB_LIST = [crossover_prob] * n_gens
    else:
        MUTPB_LIST = [float(mutation_prob)] * n_gens
        CXPB_LIST = [crossover_prob] * n_gens

    return MUTPB_LIST, CXPB_LIST


def compute_expected_diversity(
    current_generation: int, max_generations: int, func: str = "inverse_sigmoidal"
) -> float:
    """Return the target diversity curve value for ``current_generation``."""
    max_g = max(1, int(max_generations))
    generation = max(0, min(current_generation, max_g))
    midpoint = max_g / 2.0
    steepness = 0.1

    if func == "sigmoidal":
        return 1.0 / (1.0 + math.exp(-steepness * (generation - midpoint)))
    elif func == "inverse_sigmoidal":
        return 1.0 - (1.0 / (1.0 + math.exp(-steepness * (generation - midpoint))))
    elif func == "linear":
        return max(0.0, 1.0 - (generation / max_g))
    else:
        return 1.0 - (1.0 / (1.0 + math.exp(-steepness * (generation - midpoint))))


def online_expected_diversity(
    online_control: bool,
    current_generation: int,
    max_generations: int,
    current_diversity: float,
    old_mut_param: dict,
    func: str,
    std_dev_offline: float,
    eta_offline: int,
) -> tuple[float, int, dict]:
    """Adapt mutation parameters (std_dev, eta) based on expected vs. current diversity."""
    if online_control:
        expected_diversity = compute_expected_diversity(current_generation, max_generations, func)
        eps = 1e-6

        if current_generation == 0 or not old_mut_param["std_dev"]:
            std_dev = random.uniform(0.05, 0.2)
            eta = random.randint(5, 20)
        else:
            prev_std = max(0.01, float(old_mut_param["std_dev"][-1]))
            prev_eta = max(1, int(old_mut_param["eta"][-1]))

            if current_diversity < expected_diversity:
                ratio = current_diversity / max(expected_diversity, eps)
                std_dev = abs(prev_std + prev_std * ratio)
                eta = int(round(abs(prev_eta + prev_eta * ratio)))
            elif current_diversity > expected_diversity:
                ratio = expected_diversity / max(current_diversity, eps)
                std_dev = abs(prev_std - prev_std * ratio)
                eta = int(round(abs(prev_eta - prev_eta * ratio)))
            else:
                std_dev = prev_std
                eta = prev_eta

        std_dev = max(0.01, min(std_dev, 0.2))
        eta = max(1, min(eta, 20))
    else:
        std_dev = float(std_dev_offline)
        eta = int(eta_offline)

    old_mut_param["std_dev"].append(std_dev)
    old_mut_param["eta"].append(eta)
    return std_dev, eta, old_mut_param
