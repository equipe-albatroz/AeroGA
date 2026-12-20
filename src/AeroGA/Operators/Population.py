"""Functions dedicated to creating and manipulating the population."""

from __future__ import annotations

import random

from .. import settings


def generate_population_normalized(
    size: int, num_variables: int, min_values: list, max_values: list
) -> list[list[float]]:
    """Generate a population of random genes normalized to [0, 1]."""
    population: list[list[float]] = []
    for _ in range(size):
        individual: list[float] = []
        for i in range(num_variables):
            if min_values[i] == max_values[i]:
                normalized_gene = 0.0
            else:
                if isinstance(min_values[i], float) or isinstance(max_values[i], float):
                    gene = random.uniform(min_values[i], max_values[i])
                else:
                    gene = random.randint(int(min_values[i]), int(max_values[i]))
                normalized_gene = (gene - min_values[i]) / (max_values[i] - min_values[i])
            individual.append(round(float(normalized_gene), 4))
        population.append(individual)
    return population


def create_new_population(
    population: list,
    fitness_values: list,
    elite_count: int,
    penalization_list: list,
    elite: str,
    elite_fit_glob: list | None,
    elite_pop_glob: list | None,
    generation: int,
    population_size: int,
) -> tuple[list, list | None, list | None]:
    """Create the initial next-generation list populated with elite individuals."""
    new_population: list[list[float]] = []
    if elite_count <= 0 or not population or not fitness_values:
        return new_population, elite_fit_glob, elite_pop_glob

    paired = sorted(zip(population, fitness_values), key=lambda x: x[1])
    population_sorted = [list(ind) for ind, _ in paired]
    fitness_values_sorted = [fit for _, fit in paired]

    penalty_threshold = min(penalization_list) if penalization_list else float("inf")
    valid_pairs = [
        (ind, fit)
        for ind, fit in zip(population_sorted, fitness_values_sorted)
        if fit < penalty_threshold
    ]

    if not valid_pairs:
        # Keep previous global elite if available; otherwise return empty
        if elite == "global" and elite_pop_glob:
            return [list(ind) for ind in elite_pop_glob[:elite_count]], elite_fit_glob, elite_pop_glob
        return new_population, elite_fit_glob, elite_pop_glob

    if elite == "global":
        elite_pop: list[list[float]] = []
        elite_fit: list[float] = []
        for ind, fit in valid_pairs:
            if len(elite_pop) < elite_count and ind not in elite_pop:
                elite_pop.append(list(ind))
                elite_fit.append(fit)

        if elite_pop_glob is None or elite_fit_glob is None or generation == 0:
            elite_pop_glob = [list(ind) for ind in elite_pop]
            elite_fit_glob = list(elite_fit)
        else:
            for ind, fit in zip(elite_pop, elite_fit):
                if len(elite_pop_glob) < elite_count:
                    if ind not in elite_pop_glob:
                        elite_pop_glob.append(list(ind))
                        elite_fit_glob.append(fit)
                elif fit < max(elite_fit_glob) and ind not in elite_pop_glob:
                    idx = elite_fit_glob.index(max(elite_fit_glob))
                    elite_fit_glob[idx] = fit
                    elite_pop_glob[idx] = list(ind)

        new_population = [list(ind) for ind in elite_pop_glob[: min(elite_count, population_size)]]

    elif elite == "local":
        max_elites = min(elite_count, population_size)
        for ind, _ in valid_pairs:
            if len(new_population) >= max_elites:
                break
            if ind not in new_population:
                new_population.append(list(ind))

    return new_population, elite_fit_glob, elite_pop_glob


def check_population_validity(population: list) -> bool:
    """Check if every gene in the population is a valid int or float."""
    for individuo in population:
        if not all(isinstance(valor, (int, float)) for valor in individuo):
            settings.log.error("There is an invalid type within the population.")
            return False
    return True


def denormalize_individual(
    individual: list, min_values: list, max_values: list, classe: str = "default"
) -> list:
    """Denormalize a single individual from [0, 1] back to physical variable bounds."""
    rounding_value = 6 if str(classe).strip().lower() == "regular" else 4
    denormalized: list = []

    for i in range(len(individual)):
        raw_value = (individual[i] * (max_values[i] - min_values[i])) + min_values[i]
        # Clamp within physical bounds to prevent floating-point drift
        raw_value = max(min_values[i], min(raw_value, max_values[i]))
        if isinstance(min_values[i], int) and isinstance(max_values[i], int):
            denormalized.append(int(round(raw_value)))
        else:
            denormalized.append(round(float(raw_value), rounding_value))
    return denormalized


def denormalize_population(
    population: list, min_values: list, max_values: list, classe: str = "default"
) -> list[list]:
    """Denormalize the entire population."""
    return [denormalize_individual(ind, min_values, max_values, classe) for ind in population]


def init_history():
    """Initialize optimization tracking dictionaries."""
    values_gen = {"best_fit": [], "avg_fit": [], "metrics": [], "expected_diversity": []}
    history = {"ind": [], "ind_norm": [], "gen": [], "fit": [], "score": []}
    history_valid = {"ind": [], "ind_norm": [], "gen": [], "fit": [], "score": []}
    best_individual = {"ind": [], "fit": []}
    old_mut_param = {"std_dev": [], "eta": []}
    tabu_List: list = []
    return values_gen, history, history_valid, best_individual, old_mut_param, tabu_List
