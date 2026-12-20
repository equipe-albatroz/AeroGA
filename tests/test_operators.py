"""Unit and regression tests for all AeroGA operators."""

from __future__ import annotations

import pytest

from AeroGA.Operators.Crossover import (
    SBX_crossover,
    apply_crossover_operator,
    arithmetic_crossover,
    crossover_1pt,
    crossover_2pt,
)
from AeroGA.Operators.Metrics import diversity_metric
from AeroGA.Operators.Mutation import (
    compute_expected_diversity,
    gaussian_mutation,
    online_expected_diversity,
    online_parameter,
    polynomial_mutation,
)
from AeroGA.Operators.Population import (
    create_new_population,
    denormalize_individual,
    generate_population_normalized,
)
from AeroGA.Operators.Selection import (
    rank_selection,
    roulette_selection,
    tournament_selection,
)
from AeroGA.Utilities.Validity import check_bounds


def test_crossover_works_when_generations_less_than_variables():
    p1 = [0.1] * 12
    p2 = [0.9] * 12
    for method in ("arithmetic", "SBX", "1-point", "2-point"):
        out = apply_crossover_operator(method, [], p1, p2, num_generations=2, generation=0, CXPB_LIST=[1.0, 1.0])
        assert len(out) == 2
        assert len(out[0]) == 12
        assert len(out[1]) == 12


def test_crossover_2pt_does_not_mutate_parents():
    p1 = [0.1, 0.2, 0.3, 0.4, 0.5]
    p2 = [0.9, 0.8, 0.7, 0.6, 0.5]
    p1_orig = list(p1)
    p2_orig = list(p2)
    c1, c2 = crossover_2pt(p1, p2)
    assert p1 == p1_orig
    assert p2 == p2_orig
    assert len(c1) == 5 and len(c2) == 5


def test_crossover_1d_safe():
    c1, c2 = crossover_1pt([0.2], [0.8])
    assert c1 == [0.2] and c2 == [0.8]
    c3, c4 = crossover_2pt([0.2], [0.8])
    assert c3 == [0.2] and c4 == [0.8]
    c5, c6 = arithmetic_crossover([0.2], [0.8])
    c7, c8 = SBX_crossover([0.2], [0.8])
    assert 0.0 <= c5[0] <= 1.0 and 0.0 <= c6[0] <= 1.0
    assert 0.0 <= c7[0] <= 1.0 and 0.0 <= c8[0] <= 1.0


def test_denormalize_respects_regular_vs_micro_precision_and_int():
    ind = [0.33333333, 0.5]
    mins = [0.0, 0]
    maxs = [1.0, 10]
    micro = denormalize_individual(ind, mins, maxs, classe="Micro")
    regular = denormalize_individual(ind, mins, maxs, classe="Regular")
    assert micro[0] == round(0.33333333, 4)
    assert regular[0] == round(0.33333333, 6)
    assert isinstance(micro[1], int) and micro[1] == 5


def test_generate_population_normalized_handles_fixed_variable():
    pop = generate_population_normalized(5, 2, [5.0, 0.0], [5.0, 10.0])
    for ind in pop:
        assert ind[0] == 0.0
        assert 0.0 <= ind[1] <= 1.0
        denorm = denormalize_individual(ind, [5.0, 0.0], [5.0, 10.0])
        assert denorm[0] == 5.0


def test_create_new_population_local_and_global_elitism():
    pop = [[0.1, 0.1], [0.2, 0.2], [0.5, 0.5], [0.9, 0.9]]
    fits = [10.0, 2.0, 1000.0, 5.0]

    local_elites, _, _ = create_new_population(pop, fits, 2, [1000], "local", None, None, 0, 4)
    assert isinstance(local_elites, list)
    assert len(local_elites) == 2
    assert local_elites[0] == [0.2, 0.2]
    assert local_elites[1] == [0.9, 0.9]

    glob_elites, eg_fit, eg_pop = create_new_population(pop, fits, 2, [1000], "global", None, None, 0, 4)
    assert len(glob_elites) == 2
    assert eg_fit == [2.0, 5.0]

    # Generation 1 introduces a strictly better individual
    pop2 = [[0.0, 0.0], [0.8, 0.8], [0.7, 0.7], [0.6, 0.6]]
    fits2 = [0.5, 50.0, 60.0, 70.0]
    glob_elites2, eg_fit2, _ = create_new_population(pop2, fits2, 2, [1000], "global", eg_fit, eg_pop, 1, 4)
    assert [0.0, 0.0] in glob_elites2
    assert min(eg_fit2) == 0.5


def test_selection_operators_handle_negative_zero_and_small_pop():
    pop = [[0.1], [0.5]]
    fits = [-20.0, -5.0]
    for fn in (tournament_selection, roulette_selection, rank_selection):
        p1, p2 = fn(pop, fits)
        assert p1 in pop and p2 in pop

    # Equal fitness values should not divide by zero
    p1, p2 = roulette_selection(pop, [0.0, 0.0])
    assert p1 in pop and p2 in pop


def test_mutation_and_online_control_edge_cases():
    mutpb, cxpb = online_parameter(True, num_generations=1, mutation_prob=0.35)
    assert len(mutpb) == 1 and mutpb[0] == pytest.approx(0.35)
    assert len(cxpb) == 1

    old = {"std_dev": [], "eta": []}
    for gen in range(5):
        std_dev, eta, old = online_expected_diversity(
            True, gen, 5, current_diversity=0.0, old_mut_param=old, func="linear", std_dev_offline=0.2, eta_offline=15
        )
        assert 0.01 <= std_dev <= 0.2
        assert 1 <= eta <= 20

    assert 0.0 <= compute_expected_diversity(0, 10, "inverse_sigmoidal") <= 1.0

    m1 = gaussian_mutation([0.5, 0.0], [0.0, 0.0], [1.0, 0.0], 0.1)
    assert 0.0 <= m1[0] <= 1.0 and m1[1] == 0.0
    m2 = polynomial_mutation([0.5, 0.0], [0.0, 0.0], [1.0, 0.0], 10)
    assert 0.0 <= m2[0] <= 1.0 and m2[1] == 0.0


def test_diversity_metric_and_bounds_validation():
    assert diversity_metric([]) == 0.0
    assert diversity_metric([[0.5, 0.5], [0.5, 0.5]]) == 0.0
    assert diversity_metric([[0.0, 0.0], [1.0, 1.0]]) > 0.0

    with pytest.raises(ValueError):
        check_bounds([1.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        check_bounds([0.0], [5.0])
