"""Main module of the AeroGA package."""

from __future__ import annotations

import multiprocessing
import random
import threading
import time
import traceback
from statistics import mean
from typing import Callable

import numpy as np

from AeroGA.Operators.Crossover import apply_crossover_operator
from AeroGA.Operators.Evaluators import evaluate
from AeroGA.Operators.Metrics import diversity_metric
from AeroGA.Operators.Mutation import (
    compute_expected_diversity,
    gaussian_mutation,
    online_expected_diversity,
    online_parameter,
    polynomial_mutation,
)
from AeroGA.Operators.Population import (
    check_population_validity,
    create_new_population,
    denormalize_individual,
    denormalize_population,
    generate_population_normalized,
    init_history,
)
from AeroGA.Operators.Selection import apply_selection_operator
from AeroGA.Utilities.Error import ErrorType
from AeroGA.Utilities.PostProcessing import export_excell
from AeroGA.Utilities.Validity import check_bounds
from . import settings


def _is_valid_fitness(fit: float, penalization_list: list | None, objective: str) -> bool:
    """Return True if ``fit`` is considered a valid (non-penalized) solution."""
    if not penalization_list:
        return True
    if objective == "maximize":
        if fit in penalization_list:
            return False
        if min(penalization_list) < 0:
            return fit > max(penalization_list)
        return True
    return fit < min(penalization_list)


def _compute_score(fit: float, objective: str) -> float:
    """Compute the reported score from fitness."""
    if objective == "maximize":
        return float(fit)
    return float("inf") if fit == 0 else float(1.0 / fit)


def optimize(
    selection: str = "tournament",
    crossover: str = "1-point",
    mutation: str = "polynomial",
    n_threads: int = -1,
    min_values: list | None = None,
    max_values: list | None = None,
    population_size: int = 100,
    num_generations: int = 100,
    var_names: list[str] | None = None,
    classe: str = "default",
    elite_count: int = 5,
    elite: str = "local",
    Online_control: bool = True,
    control_func: str = "inverse_sigmoidal",
    mutation_prob: float = 0.35,
    std_dev_offline: float = 0.2,
    eta_offline: int = 15,
    penalization_list: list | None = None,
    fitness_fn: Callable | None = None,
    *,
    objective: str = "minimize",
    seed: int | None = None,
    parallel_backend: str = "threads",
    auto_export: bool = True,
    on_generation: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    raise_on_error: bool = False,
) -> dict | None:
    """Perform the genetic algorithm to find an optimal solution."""
    try:
        if fitness_fn is None:
            raise ValueError("fitness_fn must be provided.")
        if population_size is None or population_size < 2:
            raise ValueError("population_size must be an integer >= 2.")
        if num_generations is None or num_generations < 1:
            raise ValueError("num_generations must be an integer >= 1.")
        if objective not in ("minimize", "maximize"):
            raise ValueError("objective must be 'minimize' or 'maximize'.")

        check_bounds(max_values, min_values)

        if penalization_list is None:
            penalization_list = [1000] if objective == "minimize" else [-1000]

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        t_inicial = time.time()
        if n_threads == -1:
            n_threads = multiprocessing.cpu_count()

        num_variables = len(max_values)
        resolved_var_names = (
            list(var_names)
            if var_names is not None and len(var_names) == num_variables
            else [f"Var_{i + 1}" for i in range(num_variables)]
        )

        elite_fit_glob = None
        elite_pop_glob = None
        stopped_early = False

        settings.log.warning("****************** INITIALIZING OPTIMIZATION *******************")
        settings.log.info(
            f"Optimization initialized | mode={objective} | pop={population_size} | "
            f"gens={num_generations} | workers={n_threads} ({parallel_backend})"
        )

        values_gen, history, history_valid, best_individual, old_mut_param, tabu_List = init_history()
        values_gen["gen"] = []

        MUTPB_LIST, CXPB_LIST = online_parameter(Online_control, num_generations, mutation_prob)

        # Initial random normalized population
        population = generate_population_normalized(population_size, num_variables, min_values, max_values)
        check_population_validity(population)

        # Initial fitness evaluation
        raw_fitness = evaluate(
            denormalize_population(population, min_values, max_values, classe),
            history,
            fitness_fn,
            n_threads,
            parallel_backend=parallel_backend,
        )
        # Internal optimization always minimizes `opt_fitness`
        opt_fitness = [-f for f in raw_fitness] if objective == "maximize" else list(raw_fitness)
        internal_penalties = (
            [-p for p in penalization_list] if objective == "maximize" else list(penalization_list)
        )

        prev_diversity = diversity_metric(population)
        best_fitness_global: float | None = None
        best_ind_global: list | None = None

        for generation in range(num_generations):
            # Support graceful pause & stop between generations
            while pause_event is not None and pause_event.is_set():
                if stop_event is not None and stop_event.is_set():
                    break
                time.sleep(0.05)

            if stop_event is not None and stop_event.is_set():
                stopped_early = True
                settings.log.warning(f"Optimization stopped by user before generation {generation + 1}.")
                break

            t_gen = time.time()

            # Elitism
            new_pop, elite_fit_glob, elite_pop_glob = create_new_population(
                population,
                opt_fitness,
                elite_count,
                internal_penalties,
                elite,
                elite_fit_glob,
                elite_pop_glob,
                generation,
                population_size,
            )
            len_new_pop = len(new_pop)
            new_population = list(new_pop)

            # Selection + Crossover
            for _ in range(0, max(0, population_size - len_new_pop), 2):
                parent1, parent2 = apply_selection_operator(selection, population, opt_fitness)
                new_population = apply_crossover_operator(
                    crossover, new_population, parent1, parent2, num_generations, generation, CXPB_LIST
                )

            if len(new_population) > population_size:
                new_population = new_population[:population_size]

            # Mutation
            check_population_validity(new_population)
            expected_div = compute_expected_diversity(generation, num_generations, control_func)
            std_dev, eta, old_mut_param = online_expected_diversity(
                Online_control,
                generation,
                num_generations,
                prev_diversity,
                old_mut_param,
                control_func,
                std_dev_offline,
                eta_offline,
            )

            mut_pb = float(MUTPB_LIST[generation])
            bounds_lo = [0.0] * num_variables
            bounds_hi = [1.0] * num_variables

            # Preserve elite individuals untouched if elite_count > 0; mutate non-elites
            if mutation == "polynomial":
                population = [
                    list(ind) if idx < len_new_pop else (
                        polynomial_mutation(ind, bounds_lo, bounds_hi, eta)
                        if random.uniform(0.0, 1.0) <= mut_pb
                        else list(ind)
                    )
                    for idx, ind in enumerate(new_population)
                ]
            elif mutation == "gaussian":
                population = [
                    list(ind) if idx < len_new_pop else (
                        gaussian_mutation(ind, bounds_lo, bounds_hi, std_dev)
                        if random.uniform(0.0, 1.0) <= mut_pb
                        else list(ind)
                    )
                    for idx, ind in enumerate(new_population)
                ]
            else:
                raise ValueError(
                    f"Unknown mutation operator '{mutation}'. Expected 'polynomial' or 'gaussian'."
                )

            # Tabu list check for previously penalized solutions
            if tabu_List:
                tabu_set = {tuple(t) for t in tabu_List}
                mutated_pop = []
                for idx, ind in enumerate(population):
                    if idx >= len_new_pop and tuple(ind) in tabu_set:
                        if mutation == "polynomial":
                            ind = polynomial_mutation(ind, bounds_lo, bounds_hi, eta)
                        else:
                            ind = gaussian_mutation(ind, bounds_lo, bounds_hi, std_dev)
                    mutated_pop.append(ind)
                population = mutated_pop

            # Denormalize & evaluate generation
            denorm_pop = denormalize_population(population, min_values, max_values, classe)
            raw_fitness = evaluate(
                denorm_pop,
                history,
                fitness_fn,
                n_threads,
                parallel_backend=parallel_backend,
            )
            opt_fitness = [-f for f in raw_fitness] if objective == "maximize" else list(raw_fitness)

            # Record history
            fitness_values_valid: list[float] = []
            for i in range(len(population)):
                fit_val = raw_fitness[i]
                score = _compute_score(fit_val, objective)
                history["ind_norm"].append(list(population[i]))
                history["ind"].append(list(denorm_pop[i]))
                history["fit"].append(fit_val)
                history["gen"].append(generation + 1)
                history["score"].append(score)

                if _is_valid_fitness(fit_val, penalization_list, objective):
                    history_valid["ind_norm"].append(list(population[i]))
                    history_valid["ind"].append(list(denorm_pop[i]))
                    history_valid["fit"].append(fit_val)
                    history_valid["score"].append(score)
                    history_valid["gen"].append(generation + 1)
                    fitness_values_valid.append(fit_val)
                else:
                    tabu_List.append(list(population[i]))

            # Best individual in current generation
            best_gen_idx = opt_fitness.index(min(opt_fitness))
            gen_best_fit = raw_fitness[best_gen_idx]
            gen_best_ind = list(denorm_pop[best_gen_idx])

            best_individual["ind"].append(gen_best_ind)
            best_individual["fit"].append(gen_best_fit)

            # Update global best
            is_better = (
                best_fitness_global is None
                or (gen_best_fit < best_fitness_global if objective == "minimize" else gen_best_fit > best_fitness_global)
            )
            if is_better:
                best_fitness_global = gen_best_fit
                best_ind_global = list(gen_best_ind)

            current_div = diversity_metric(population)
            prev_diversity = current_div
            avg_fit = float(mean(fitness_values_valid)) if fitness_values_valid else None

            values_gen["gen"].append(generation + 1)
            values_gen["best_fit"].append(best_fitness_global)
            values_gen["avg_fit"].append(avg_fit)
            values_gen["metrics"].append(current_div)
            values_gen["expected_diversity"].append(round(expected_div, 4))

            gen_elapsed = time.time() - t_gen
            total_elapsed = time.time() - t_inicial
            gen_score = _compute_score(gen_best_fit, objective)
            global_score = _compute_score(best_fitness_global, objective)

            settings.log.info(
                f"Generation: {generation + 1}/{num_generations} | Time: {round(gen_elapsed, 2)}s | "
                f"Best Fitness: {round(gen_best_fit, 6)} -> Score: {round(gen_score, 4) if np.isfinite(gen_score) else 'inf'} | "
                f"Avg(valid): {round(avg_fit, 6) if avg_fit is not None else 'N/A'} | "
                f"Diversity: {round(current_div, 4)}"
            )

            if on_generation is not None:
                on_generation(
                    {
                        "generation": generation + 1,
                        "total_generations": num_generations,
                        "best_fit_gen": gen_best_fit,
                        "best_fit_global": best_fitness_global,
                        "avg_fit": avg_fit,
                        "diversity": current_div,
                        "expected_diversity": round(expected_div, 4),
                        "best_ind_gen": gen_best_ind,
                        "best_ind_global": best_ind_global,
                        "score_global": global_score,
                        "valid_count": len(fitness_values_valid),
                        "pop_size": len(population),
                        "valid_ratio": len(fitness_values_valid) / max(len(population), 1),
                        "gen_time": gen_elapsed,
                        "elapsed_time": total_elapsed,
                    }
                )

        elapsed_total = round(time.time() - t_inicial, 2)

        if best_individual["fit"]:
            best_idx = (
                best_individual["fit"].index(min(best_individual["fit"]))
                if objective == "minimize"
                else best_individual["fit"].index(max(best_individual["fit"]))
            )
            final_best_ind = best_individual["ind"][best_idx]
            final_best_fit = best_individual["fit"][best_idx]
            final_best_score = _compute_score(final_best_fit, objective)
        else:
            final_best_ind = []
            final_best_fit = None
            final_best_score = None

        settings.log.warning("***************************** END ******************************")
        settings.log.warning(f"Best Global Individual: {final_best_ind}")
        settings.log.warning(f"Best Global Fitness: {final_best_fit}")
        if final_best_score is not None:
            settings.log.warning(f"Best Global Score: {final_best_score}")
        settings.log.warning(f"Tempo de Execução: {elapsed_total}s")

        out = {
            "history": history,
            "history_valid": history_valid,
            "best_individual": best_individual,
            "values_gen": values_gen,
            "var_names": resolved_var_names,
            "min_values": list(min_values),
            "max_values": list(max_values),
            "objective": objective,
            "stopped_early": stopped_early,
            "elapsed_time": elapsed_total,
            "best_global": {
                "ind": final_best_ind,
                "fit": final_best_fit,
                "score": final_best_score,
            },
        }

        if auto_export and history["ind"]:
            export_excell(out, var_names=resolved_var_names)

        return out

    except Exception as e:
        traceback_info = traceback.extract_tb(e.__traceback__)
        error = ErrorType(type(e).__name__, str(e), "Optimize", traceback_info)
        settings.log.error(error.message)
        if raise_on_error:
            raise
        return None
