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

from fermat_optics.problems.plane_mirror import (  # noqa: E402
    PlaneMirrorConfig,
    run_plane_mirror,
)


def _float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def _int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell-sizes", type=_float_list, default=[1.0, 0.5])
    parser.add_argument("--interior-points", type=_int_list, default=[1, 3, 7])
    parser.add_argument("--angles", type=_float_list, default=[10, 20, 30, 40, 50, 60])
    parser.add_argument(
        "--phase-fractions",
        type=_float_list,
        default=[0.0, 0.07, 0.19, 0.33, 0.47, 0.61, 0.77, 0.91],
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    return parser.parse_args()


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile of an empty sample.")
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
    angles_deg: list[float],
    phase_fractions: list[float],
) -> list[dict[str, float | int]]:
    records: list[dict[str, float | int]] = []
    for cell_size in cell_sizes:
        for interior_points in side_points:
            for angle_deg in angles_deg:
                tangent = math.tan(math.radians(angle_deg))
                for phase_fraction in phase_fractions:
                    shift = phase_fraction * cell_size
                    source = (shift - 2.0 * tangent, 2.0)
                    target = (shift + 3.0 * tangent, 3.0)
                    run = run_plane_mirror(
                        PlaneMirrorConfig(
                            source=source,
                            target=target,
                            cell_size=cell_size,
                            interior_points_per_side=interior_points,
                        )
                    )
                    metrics = run.metrics
                    records.append(
                        {
                            "cell_size": cell_size,
                            "interior_points_per_side": interior_points,
                            "angle_deg": angle_deg,
                            "phase_fraction": phase_fraction,
                            "shift": shift,
                            "relative_optical_path_error_abs": abs(
                                metrics.relative_optical_path_error
                            ),
                            "contact_error": metrics.contact_error,
                            "contact_error_over_h": metrics.contact_error / cell_size,
                            "macro_angle_residual_deg": metrics.macro_angle_residual_deg,
                            "local_angle_residual_deg": metrics.local_angle_residual_deg,
                            "approximate_path_hausdorff": metrics.approximate_path_hausdorff,
                            "graph_nodes": metrics.graph_nodes,
                            "graph_edges": metrics.graph_edges,
                            "runtime_seconds": metrics.build_seconds + metrics.solve_seconds,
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
        "macro_angle_residual_deg",
        "local_angle_residual_deg",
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


def save_table(rows: list[dict[str, float | int]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_summary_plot(summary: list[dict[str, float | int]], output: Path) -> None:
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), constrained_layout=True)
    panels = (
        ("relative_optical_path_error_abs", "Relative OPL error", True),
        ("contact_error", "Reflection-point error", True),
        ("macro_angle_residual_deg", "Macroscopic angle residual (deg)", False),
        ("local_angle_residual_deg", "Local angle residual (deg)", False),
    )

    for cell_size in sorted({float(row["cell_size"]) for row in summary}, reverse=True):
        subset = sorted(
            (row for row in summary if float(row["cell_size"]) == cell_size),
            key=lambda row: int(row["interior_points_per_side"]),
        )
        x = [int(row["interior_points_per_side"]) for row in subset]
        for axis, (metric, title, logarithmic) in zip(axes.flat, panels):
            median = [float(row[f"{metric}_median"]) for row in subset]
            p90 = [float(row[f"{metric}_p90"]) for row in subset]
            axis.plot(x, median, marker="o", label=rf"$h={cell_size:g}$ median")
            axis.plot(x, p90, marker="s", ls="--", label=rf"$h={cell_size:g}$ p90")
            axis.set(title=title, xlabel="interior points per cell side")
            if logarithmic:
                axis.set_yscale("log")
            axis.grid(color="0.9", lw=0.7)
            axis.legend(frameon=False, fontsize=7)

    figure.savefig(output, dpi=300)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    raw = run_ensemble(
        args.cell_sizes,
        args.interior_points,
        args.angles,
        args.phase_fractions,
    )
    summary = summarize(raw)
    save_table(raw, args.output_dir / "plane_mirror_bias_raw.csv")
    save_table(summary, args.output_dir / "plane_mirror_bias_summary.csv")
    save_summary_plot(summary, args.output_dir / "plane_mirror_bias.png")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()

