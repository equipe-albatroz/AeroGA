"""Dedicated functions for post-processing, sensitivity analysis, and exporting/importing results."""

from __future__ import annotations

import json
import os
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from AeroGA import settings
from AeroGA.Utilities.Error import ErrorType
from AeroGA.Utilities.paths import get_output_dir


def out_to_dataframe(out: dict, var_names: list[str] | None = None, valid_only: bool = False) -> pd.DataFrame:
    """Convert an AeroGA ``out`` result dictionary into a tidy pandas DataFrame."""
    source = out["history_valid"] if valid_only else out["history"]
    inds = source.get("ind", [])
    if not inds:
        return pd.DataFrame()

    num_var = len(inds[0])
    resolved_names = var_names or out.get("var_names")
    if not resolved_names or len(resolved_names) != num_var:
        resolved_names = [f"Var_{i + 1}" for i in range(num_var)]

    df = pd.DataFrame(inds, columns=resolved_names)
    df["gen"] = list(source.get("gen", []))
    df["fit"] = list(source.get("fit", []))
    df["Score"] = list(source.get("score", []))

    # Tag validity when returning full history
    if not valid_only:
        valid_set = set(
            zip(
                out.get("history_valid", {}).get("gen", []),
                out.get("history_valid", {}).get("fit", []),
            )
        )
        df["valid"] = [
            (g, f) in valid_set for g, f in zip(df["gen"], df["fit"])
        ]
    else:
        df["valid"] = True

    return df


def export_results(
    out: dict,
    file_path: str | os.PathLike[str],
    var_names: list[str] | None = None,
    valid_only: bool = False,
) -> Path:
    """Export optimization results to ``.xlsx``, ``.csv``, or ``.json``."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df = out_to_dataframe(out, var_names=var_names, valid_only=valid_only)
    suffix = target.suffix.lower()

    if suffix == ".csv":
        df.to_csv(target, index=False)
    elif suffix == ".json":
        payload = {
            "summary": {
                "objective": out.get("objective", "minimize"),
                "elapsed_time": out.get("elapsed_time"),
                "stopped_early": out.get("stopped_early", False),
                "best_global": out.get("best_global"),
                "var_names": var_names or out.get("var_names"),
                "min_values": out.get("min_values"),
                "max_values": out.get("max_values"),
            },
            "values_gen": out.get("values_gen", {}),
            "records": df.replace([np.inf, -np.inf], None).to_dict(orient="records"),
        }
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    else:
        # Default to Excel (.xlsx) with Data + Summary sheets
        with pd.ExcelWriter(target, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Results", index=False)
            vg = out.get("values_gen", {})
            if vg.get("best_fit"):
                n_g = len(vg["best_fit"])
                gen_df = pd.DataFrame(
                    {
                        "gen": vg.get("gen", list(range(1, n_g + 1))),
                        "best_fit": vg["best_fit"],
                        "avg_fit": vg.get("avg_fit", [None] * n_g),
                        "diversity": vg.get("metrics", [None] * n_g)[:n_g],
                    }
                )
                gen_df.to_excel(writer, sheet_name="Generations", index=False)

    return target


def load_results_file(file_path: str | os.PathLike[str]) -> pd.DataFrame:
    """Load an existing ``.xlsx`` or ``.csv`` results file into a DataFrame."""
    path = Path(file_path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    # Normalize standard column names if present
    if "valid" not in df.columns:
        df["valid"] = True
    return df


def sensibility(
    individual: list,
    fitness_fn: Callable,
    increment: float | list[float],
    min_values: list,
    max_values: list,
    var_names: list[str] | None = None,
    save_excel: bool = True,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """One-at-a-time sensitivity analysis around ``individual``.

    Returns a DataFrame with columns ``['nvar', 'var_name', 'value', 'fit']``.
    """
    try:
        records: dict[str, list] = {"nvar": [], "var_name": [], "value": [], "fit": []}
        num_vars = len(individual)
        names = (
            var_names
            if var_names is not None and len(var_names) == num_vars
            else [f"Var_{i + 1}" for i in range(num_vars)]
        )

        if isinstance(increment, (int, float)):
            step = [
                1 if isinstance(min_values[i], int) and isinstance(max_values[i], int) else float(increment)
                for i in range(num_vars)
            ]
        elif isinstance(increment, list):
            step = list(increment)
        else:
            raise ValueError("increment must be a float, int, or list of step sizes.")

        for i in range(num_vars):
            settings.log.info(f"Sensitivity sweep: variable {i + 1}/{num_vars} ({names[i]})")
            if step[i] == 0 or max_values[i] <= min_values[i]:
                continue

            is_int = isinstance(min_values[i], int) and isinstance(max_values[i], int)
            values = (
                range(int(min_values[i]), int(max_values[i]) + 1, max(1, int(round(step[i]))))
                if is_int
                else np.arange(float(min_values[i]), float(max_values[i]) + 1e-12, float(step[i]))
            )
            for new_value in values:
                new_individual = list(individual)
                val = int(new_value) if is_int else float(new_value)
                new_individual[i] = val
                records["nvar"].append(i)
                records["var_name"].append(names[i])
                records["value"].append(val)
                records["fit"].append(float(fitness_fn(new_individual)))

        df = pd.DataFrame(records)

        if save_excel and not df.empty:
            dt_string = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
            folder = Path(output_dir) if output_dir else get_output_dir("Results_AeroGA")
            folder.mkdir(parents=True, exist_ok=True)
            df.to_excel(folder / f"Sensibility_{dt_string}.xlsx", index=False)

        return df
    except Exception as e:
        ErrorType(type(e).__name__, str(e), "sensibility", traceback.extract_tb(e.__traceback__))
        raise


def export_excell(
    out: dict,
    output_dir: str | Path | None = None,
    var_names: list[str] | None = None,
) -> Path | None:
    """Export optimization history to an Excel workbook inside ``Results_AeroGA``."""
    try:
        dt_string = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
        folder = Path(output_dir) if output_dir else get_output_dir("Results_AeroGA")
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"Results_{dt_string}.xlsx"
        return export_results(out, target, var_names=var_names)
    except Exception as e:
        ErrorType(type(e).__name__, str(e), "export_excell", traceback.extract_tb(e.__traceback__))
        return None
