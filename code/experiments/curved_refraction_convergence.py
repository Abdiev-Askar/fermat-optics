#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fermat_optics.problems.curved_refraction import (  # noqa: E402
    CurvedRefractionConfig,
    run_curved_refraction,
)


def _float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def _int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell-sizes", type=_float_list, default=[1.0, 0.5])
    parser.add_argument("--interior-points", type=_int_list, default=[3, 7, 15])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "stage5",
    )
    return parser.parse_args()


def run_matrix(
    cell_sizes: list[float],
    side_points: list[int],
) -> list[dict]:
    records: list[dict] = []
    for cell_size in cell_sizes:
        for interior_points in side_points:
            run = run_curved_refraction(
                CurvedRefractionConfig(
                    cell_size=cell_size,
                    interior_points_per_side=interior_points,
                )
            )
            metrics = run.metrics
            if metrics.interface_contact_count != 1:
                raise RuntimeError("Curved ray did not have exactly one contact.")
            records.append(
                {
                    "cell_size": cell_size,
                    "interior_points_per_side": interior_points,
                    "comparison_status": metrics.comparison_status,
                    "stationary_ray_count": metrics.stationary_ray_count,
                    "relative_optical_path_error": metrics.relative_optical_path_error,
                    "contact_error": metrics.contact_error,
                    "macro_snell_residual_normalized": (
                        metrics.macro_snell_residual_normalized
                    ),
                    "local_snell_residual_normalized": (
                        metrics.local_snell_residual_normalized
                    ),
                    "approximate_path_hausdorff": metrics.approximate_path_hausdorff,
                    "interface_contact_count": metrics.interface_contact_count,
                    "conforming_cut_cells": metrics.conforming_cut_cells,
                    "surface_nodes": metrics.surface_nodes,
                    "rejected_interface_chords": metrics.rejected_interface_chords,
                    "graph_nodes": metrics.graph_nodes,
                    "graph_edges": metrics.graph_edges,
                    "runtime_seconds": metrics.build_seconds + metrics.solve_seconds,
                }
            )
    return records


def save_csv(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), constrained_layout=True)
    panels = (
        ("relative_optical_path_error", "Relative OPL error"),
        ("contact_error", "Circle-contact error"),
        ("macro_snell_residual_normalized", "Macro Snell residual"),
        ("local_snell_residual_normalized", "Local Snell residual"),
    )
    for cell_size in sorted({float(row["cell_size"]) for row in rows}, reverse=True):
        subset = sorted(
            (row for row in rows if float(row["cell_size"]) == cell_size),
            key=lambda row: int(row["interior_points_per_side"]),
        )
        x_values = [int(row["interior_points_per_side"]) for row in subset]
        for axis, (metric, title) in zip(axes.flat, panels):
            y_values = [
                float(row[metric]) if row.get("comparison_status") == "reference_available"
                and row[metric] is not None and float(row[metric]) > 0.0 else float("nan")
                for row in subset
            ]
            axis.plot(x_values, y_values, marker="o", label=rf"$h={cell_size:g}$")
            axis.set(
                title=title,
                xlabel="interior points per cell side q",
                yscale="log",
            )
            axis.grid(color="0.9", lw=0.7)
            axis.legend(frameon=False)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    records = run_matrix(args.cell_sizes, args.interior_points)
    save_csv(records, args.output_dir / "curved_refraction_convergence.csv")
    save_plot(records, args.output_dir / "curved_refraction_convergence.png")
    for row in records:
        print(row)


if __name__ == "__main__":
    main()
