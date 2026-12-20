"""Benchmark fitness functions for testing and validating AeroGA.

Every function accepts a sequence ``x`` of numeric design variables (float/int)
and returns a scalar float fitness value. By default AeroGA minimizes fitness
(smaller is better), with ``score = 1 / fitness``.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def sphere(x: Sequence[float]) -> float:
    """Sphere function (unimodal, smooth, convex).

    Recommended bounds: [-5.12, 5.12] for all variables (any dimension D >= 1).
    Global minimum: f(0, ..., 0) = 0.0
    """
    arr = np.asarray(x, dtype=float)
    return float(np.sum(arr**2))


def rastrigin(x: Sequence[float]) -> float:
    """Rastrigin function (highly multimodal with regular local minima).

    Recommended bounds: [-5.12, 5.12] for all variables (any dimension D >= 1).
    Global minimum: f(0, ..., 0) = 0.0
    """
    arr = np.asarray(x, dtype=float)
    n = arr.size
    return float(10.0 * n + np.sum(arr**2 - 10.0 * np.cos(2.0 * np.pi * arr)))


def rosenbrock(x: Sequence[float]) -> float:
    """Rosenbrock banana valley function (narrow curved global optimum valley).

    Recommended bounds: [-2.048, 2.048] or [-5.0, 10.0] (dimension D >= 2).
    Global minimum: f(1, ..., 1) = 0.0
    """
    arr = np.asarray(x, dtype=float)
    if arr.size < 2:
        return float((1.0 - arr[0]) ** 2)
    return float(np.sum(100.0 * (arr[1:] - arr[:-1] ** 2) ** 2 + (1.0 - arr[:-1]) ** 2))


def ackley(x: Sequence[float]) -> float:
    """Ackley function (nearly flat outer region with a deep central funnel).

    Recommended bounds: [-32.768, 32.768] or [-5.0, 5.0] (any dimension D >= 1).
    Global minimum: f(0, ..., 0) = 0.0
    """
    arr = np.asarray(x, dtype=float)
    n = arr.size
    sum_sq = float(np.sum(arr**2))
    sum_cos = float(np.sum(np.cos(2.0 * np.pi * arr)))
    term1 = -20.0 * math.exp(-0.2 * math.sqrt(sum_sq / n))
    term2 = -math.exp(sum_cos / n)
    return float(term1 + term2 + 20.0 + math.e)


def griewank(x: Sequence[float]) -> float:
    """Griewank function (many widespread, regularly distributed local minima).

    Recommended bounds: [-600.0, 600.0] or [-10.0, 10.0] (any dimension D >= 1).
    Global minimum: f(0, ..., 0) = 0.0
    """
    arr = np.asarray(x, dtype=float)
    indices = np.arange(1, arr.size + 1, dtype=float)
    sum_term = float(np.sum(arr**2) / 4000.0)
    prod_term = float(np.prod(np.cos(arr / np.sqrt(indices))))
    return float(sum_term - prod_term + 1.0)


def schwefel(x: Sequence[float]) -> float:
    """Schwefel function (deceptive multimodal landscape with distant optimum).

    Recommended bounds: [-500.0, 500.0] for all variables (any dimension D >= 1).
    Global minimum: f(420.9687, ..., 420.9687) ~= 0.0
    """
    arr = np.asarray(x, dtype=float)
    n = arr.size
    return float(418.9829 * n - np.sum(arr * np.sin(np.sqrt(np.abs(arr)))))


def aero_wing_demo(x: Sequence[float]) -> float:
    """Demo AeroDesign wing sizing objective (minimizes 1 / payload_score).

    Expects 5 variables (uses defaults if fewer are provided):
      x[0] = span b [m]          (bounds: 1.2 .. 2.4)
      x[1] = root chord c_r [m]  (bounds: 0.20 .. 0.45)
      x[2] = taper ratio lambda  (bounds: 0.40 .. 1.00)
      x[3] = incidence iw [deg]  (bounds: 0.0 .. 6.0)
      x[4] = airfoil_idx [int]   (bounds: 0 .. 4)

    Returns penalty 1000.0 when geometric/aerodynamic constraints are violated
    (aspect ratio out of [4.5, 11.0] or wing area out of [0.35, 0.95] m^2).
    """
    b = float(x[0]) if len(x) > 0 else 1.8
    c_root = float(x[1]) if len(x) > 1 else 0.30
    taper = float(x[2]) if len(x) > 2 else 0.70
    iw = float(x[3]) if len(x) > 3 else 2.5
    airfoil_idx = int(round(x[4])) if len(x) > 4 else 2

    # Wing geometry
    c_tip = c_root * taper
    area = 0.5 * (c_root + c_tip) * b
    if area <= 1e-6:
        return 1000.0
    aspect_ratio = (b**2) / area

    # Constraints (penalized with 1000.0 like AeroGA MDO conventions)
    if aspect_ratio < 4.5 or aspect_ratio > 11.0:
        return 1000.0
    if area < 0.35 or area > 0.95:
        return 1000.0

    # Synthetic aerodynamic polar model per airfoil family
    cl_max_table = [1.35, 1.52, 1.68, 1.60, 1.45]
    cd0_table = [0.018, 0.021, 0.025, 0.023, 0.019]
    idx = max(0, min(airfoil_idx, len(cl_max_table) - 1))

    cl_design = min(cl_max_table[idx], 0.45 + 0.11 * iw)
    oswald_e = 0.85 - 0.18 * (taper - 0.55) ** 2
    cd = cd0_table[idx] + (cl_design**2) / (math.pi * aspect_ratio * max(oswald_e, 0.4))

    # Simplified lift-to-weight payload proxy
    lift_proxy = cl_design * area * 12.0
    drag_penalty = 8.0 * cd * area
    struct_mass = 0.45 + 0.18 * (b**1.7) + 0.35 * area
    payload_score = lift_proxy - drag_penalty - struct_mass

    if payload_score <= 0.05:
        return 1000.0

    # AeroGA minimizes fitness (1 / score)
    return float(1.0 / payload_score)
