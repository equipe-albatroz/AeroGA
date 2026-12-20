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

# #####################################################################################
# ################################## New Population ###################################
# #####################################################################################

def create_new_population(population: list, fitness_values: list, elite_count: int, penalization_list: list, elite: str, elite_fit_glob: list, elite_pop_glob: list, generation: int, population_size: int):
    new_population = []
    elite_count_gen = 0

    population_sorted, fitness_values_sorted = zip(*sorted(zip(population, fitness_values), key=lambda x: x[1]))

    if elite_count != 0 and fitness_values_sorted and penalization_list and mean(fitness_values_sorted) < min(penalization_list):
        if elite == "global":
            elite_pop, elite_fit = [], []
            
            for ind, fit in zip(population_sorted, fitness_values_sorted):
                if len(elite_pop) < elite_count and ind not in elite_pop:
                    elite_pop.append(ind)
                    elite_fit.append(fit)

            if generation == 0:
                new_population = elite_pop[:]
                elite_pop_glob = elite_pop[:]
                elite_fit_glob = elite_fit[:]
            else:
                for j in range(len(elite_fit)):
                    if elite_fit[j] < max(elite_fit_glob) and elite_fit[j] not in elite_fit_glob:
                        idx = elite_fit_glob.index(max(elite_fit_glob))
                        elite_fit_glob[idx] = elite_fit[j]
                        elite_pop_glob[idx] = elite_pop[j]
                new_population = elite_pop_glob[:]

            # print("Elite_glob_pop: ", new_population)

        elif elite == "local":
            elite_pop, elite_fit = [], []
            
            count_lst = list({x for x in fitness_values_sorted if fitness_values_sorted.count(x)})
            for penality in penalization_list:
                if penality in count_lst:
                    del count_lst[count_lst.index(penality)]
            count = len(count_lst)

            if count < elite_count: 
                elite_count_gen = count
            else:
                elite_count_gen = elite_count
            
            for ind, fit in zip(population_sorted, fitness_values_sorted):
                if len(elite_pop) < elite_count_gen and ind not in elite_pop:
                    elite_pop.append(ind)
                    elite_fit.append(fit)

            new_population = elite_pop[:]
    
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
    values_gen = {"best_fit":[],"avg_fit":[],"metrics":[]}
    history = {"ind":[], "ind_norm":[],"gen":[],"fit":[],"score":[]}
    history_valid = {"ind":[], "ind_norm":[], "gen":[],"fit":[],"score":[]}
    best_individual = {"ind":[],"fit":[]}
    old_mut_param = {"std_dev":[],"eta":[]}
    tabu_List = []
    return values_gen, history, history_valid, best_individual, old_mut_param, tabu_List
