#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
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
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    return parser.parse_args()


def run_experiment(cell_sizes: list[float], side_points: list[int]) -> list[dict[str, float | int]]:
    records: list[dict[str, float | int]] = []
    for cell_size in cell_sizes:
        for interior_points in side_points:
            run = run_plane_mirror(
                PlaneMirrorConfig(
                    cell_size=cell_size,
                    interior_points_per_side=interior_points,
                )
            )
            metrics = run.metrics
            records.append(
                {
                    "cell_size": cell_size,
                    "interior_points_per_side": interior_points,
                    "intervals_per_side": interior_points + 1,
                    "boundary_point_spacing": cell_size / (interior_points + 1),
                    "graph_nodes": metrics.graph_nodes,
                    "graph_edges": metrics.graph_edges,
                    "contact_error": metrics.contact_error,
                    "signed_optical_path_error": metrics.signed_optical_path_error,
                    "relative_optical_path_error": metrics.relative_optical_path_error,
                    "macro_angle_residual_deg": metrics.macro_angle_residual_deg,
                    "local_angle_residual_deg": metrics.local_angle_residual_deg,
                    "approximate_path_hausdorff": metrics.approximate_path_hausdorff,
                    "mirror_contact_count": metrics.mirror_contact_count,
                    "build_seconds": metrics.build_seconds,
                    "solve_seconds": metrics.solve_seconds,
                    "edge_relaxations_total": metrics.edge_relaxations_total,
                }
            )
    return records


def save_csv(records: list[dict[str, float | int]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_plot(records: list[dict[str, float | int]], output: Path) -> None:
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    tiny = 1e-15
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), constrained_layout=True)
    for cell_size in sorted({float(row["cell_size"]) for row in records}, reverse=True):
        subset = sorted(
            (row for row in records if float(row["cell_size"]) == cell_size),
            key=lambda row: int(row["interior_points_per_side"]),
        )
        x = [int(row["interior_points_per_side"]) for row in subset]
        label = rf"$h={cell_size:g}$"
        axes[0, 0].plot(
            x,
            [max(tiny, abs(float(row["relative_optical_path_error"]))) for row in subset],
            marker="o",
            label=label,
        )
        axes[0, 1].plot(
            x,
            [max(tiny, float(row["contact_error"])) for row in subset],
            marker="o",
            label=label,
        )
        axes[1, 0].plot(
            x,
            [max(tiny, float(row["macro_angle_residual_deg"])) for row in subset],
            marker="o",
            label=label + " macro",
        )
        axes[1, 0].plot(
            x,
            [max(tiny, float(row["local_angle_residual_deg"])) for row in subset],
            marker="s",
            ls="--",
            label=label + " local",
        )

    axes[0, 0].set(title="Optical-path error", ylabel="relative error", yscale="log")
    axes[0, 1].set(title="Reflection-point error", ylabel=r"$|P_*-P_{exact}|$", yscale="log")
    axes[1, 0].set(title="Reflection-law residual", ylabel="degrees")

    ordered = sorted(records, key=lambda row: float(row["relative_optical_path_error"]), reverse=True)
    axes[1, 1].scatter(
        [max(tiny, abs(float(row["relative_optical_path_error"]))) for row in ordered],
        [float(row["build_seconds"]) + float(row["solve_seconds"]) for row in ordered],
        c=[float(row["cell_size"]) for row in ordered],
        cmap="viridis",
        edgecolor="black",
        linewidth=0.4,
    )
    axes[1, 1].set(
        title="Runtime versus accuracy",
        xlabel="relative optical-path error",
        ylabel="seconds",
        xscale="log",
        yscale="log",
    )

    for axis in axes.flat:
        axis.grid(color="0.9", lw=0.7)
        if axis is not axes[1, 1]:
            axis.set_xlabel("interior points per cell side")
            axis.legend(frameon=False, fontsize=8)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    records = run_experiment(args.cell_sizes, args.interior_points)
    save_csv(records, args.output_dir / "plane_mirror_convergence.csv")
    save_plot(records, args.output_dir / "plane_mirror_convergence.png")
    for record in records:
        print(record)


if __name__ == "__main__":
    main()
