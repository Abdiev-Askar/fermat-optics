#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fermat_optics.problems.tilted_refraction import (  # noqa: E402
    TiltedRefractionConfig,
    run_tilted_refraction,
)


PHASE_PAIRS = (
    (0.00, 0.00),
    (0.11, 0.37),
    (0.23, 0.71),
    (0.39, 0.13),
    (0.52, 0.89),
    (0.68, 0.47),
    (0.81, 0.24),
    (0.93, 0.62),
)


def _float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def _int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell-sizes", type=_float_list, default=[1.0, 0.5])
    parser.add_argument("--interior-points", type=_int_list, default=[3, 7])
    parser.add_argument("--index-ratios", type=_float_list, default=[1.2, 1.5, 2.0])
    parser.add_argument("--interface-angles", type=_float_list, default=[7, 23, 41, 67])
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    return parser.parse_args()


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def run_ensemble(
    cell_sizes: list[float],
    side_points: list[int],
    index_ratios: list[float],
    interface_angles_deg: list[float],
) -> list[dict[str, float | int]]:
    records: list[dict[str, float | int]] = []
    for cell_size in cell_sizes:
        for interior_points in side_points:
            for index_ratio in index_ratios:
                for interface_angle_deg in interface_angles_deg:
                    for x_phase, y_phase in PHASE_PAIRS:
                        run = run_tilted_refraction(
                            TiltedRefractionConfig(
                                interface_point=(
                                    x_phase * cell_size,
                                    y_phase * cell_size,
                                ),
                                interface_angle_deg=interface_angle_deg,
                                cell_size=cell_size,
                                interior_points_per_side=interior_points,
                                index_positive=1.0,
                                index_negative=index_ratio,
                            )
                        )
                        metrics = run.metrics
                        if metrics.interface_contact_count != 1:
                            raise RuntimeError("Tilted path violated the one-contact invariant.")
                        if metrics.signed_optical_path_error < -1e-11:
                            raise RuntimeError("A graph path beat the continuous lower bound.")
                        records.append(
                            {
                                "cell_size": cell_size,
                                "interior_points_per_side": interior_points,
                                "index_ratio": index_ratio,
                                "interface_angle_deg": interface_angle_deg,
                                "x_phase": x_phase,
                                "y_phase": y_phase,
                                "relative_optical_path_error_abs": abs(
                                    metrics.relative_optical_path_error
                                ),
                                "contact_error": metrics.contact_error,
                                "contact_error_over_h": metrics.contact_error / cell_size,
                                "macro_snell_residual_normalized": (
                                    metrics.macro_snell_residual_normalized
                                ),
                                "local_snell_residual_normalized": (
                                    metrics.local_snell_residual_normalized
                                ),
                                "macro_angle_error_deg": max(
                                    metrics.macro_incidence_error_deg,
                                    metrics.macro_refraction_error_deg,
                                ),
                                "local_angle_error_deg": max(
                                    metrics.local_incidence_error_deg,
                                    metrics.local_refraction_error_deg,
                                ),
                                "approximate_path_hausdorff": (
                                    metrics.approximate_path_hausdorff
                                ),
                                "conforming_cut_cells": metrics.conforming_cut_cells,
                                "surface_nodes": metrics.surface_nodes,
                                "graph_nodes": metrics.graph_nodes,
                                "graph_edges": metrics.graph_edges,
                                "runtime_seconds": (
                                    metrics.build_seconds + metrics.solve_seconds
                                ),
                            }
                        )
    return records


def summarize(records: list[dict[str, float | int]]) -> list[dict[str, float | int]]:
    groups = sorted(
        {
            (float(row["cell_size"]), int(row["interior_points_per_side"]))
            for row in records
        },
        reverse=True,
    )
    metrics = (
        "relative_optical_path_error_abs",
        "contact_error",
        "contact_error_over_h",
        "macro_snell_residual_normalized",
        "local_snell_residual_normalized",
        "macro_angle_error_deg",
        "local_angle_error_deg",
        "approximate_path_hausdorff",
        "runtime_seconds",
    )
    summary: list[dict[str, float | int]] = []
    for cell_size, interior_points in groups:
        subset = [
            row
            for row in records
            if float(row["cell_size"]) == cell_size
            and int(row["interior_points_per_side"]) == interior_points
        ]
        item: dict[str, float | int] = {
            "cell_size": cell_size,
            "interior_points_per_side": interior_points,
            "sample_count": len(subset),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in subset]
            item[f"{metric}_median"] = statistics.median(values)
            item[f"{metric}_p90"] = _percentile(values, 0.90)
            item[f"{metric}_max"] = max(values)
        summary.append(item)
    return summary


def save_csv(rows: list[dict[str, float | int]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_summary_plot(summary: list[dict[str, float | int]], output: Path) -> None:
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    tiny = 1e-15
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), constrained_layout=True)
    panels = (
        ("relative_optical_path_error_abs", "Relative OPL error"),
        ("contact_error", "Interface-contact error"),
        ("macro_snell_residual_normalized", "Macroscopic Snell residual"),
        ("local_snell_residual_normalized", "Local Snell residual"),
    )
    for cell_size in sorted({float(row["cell_size"]) for row in summary}, reverse=True):
        subset = sorted(
            (row for row in summary if float(row["cell_size"]) == cell_size),
            key=lambda row: int(row["interior_points_per_side"]),
        )
        x_values = [int(row["interior_points_per_side"]) for row in subset]
        for axis, (metric, title) in zip(axes.flat, panels):
            median = [max(tiny, float(row[f"{metric}_median"])) for row in subset]
            p90 = [max(tiny, float(row[f"{metric}_p90"])) for row in subset]
            axis.plot(x_values, median, marker="o", label=rf"$h={cell_size:g}$ median")
            axis.plot(
                x_values,
                p90,
                marker="s",
                ls="--",
                label=rf"$h={cell_size:g}$ p90",
            )
            axis.set(title=title, xlabel="interior points per cell side", yscale="log")
            axis.grid(color="0.9", lw=0.7)
            axis.legend(frameon=False, fontsize=7)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    raw = run_ensemble(
        args.cell_sizes,
        args.interior_points,
        args.index_ratios,
        args.interface_angles,
    )
    summary = summarize(raw)
    save_csv(raw, args.output_dir / "tilted_refraction_bias_raw.csv")
    save_csv(summary, args.output_dir / "tilted_refraction_bias_summary.csv")
    save_summary_plot(summary, args.output_dir / "tilted_refraction_bias.png")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
