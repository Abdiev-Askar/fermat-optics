from __future__ import annotations

from pathlib import Path

from .problems.curved_refraction import CurvedRefractionRun
from .problems.flat_refraction import FlatRefractionRun
from .problems.plane_mirror import PlaneMirrorRun
from .problems.tilted_refraction import TiltedRefractionRun


def _configure_matplotlib() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 400,
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_plane_mirror_geometry(
    run: PlaneMirrorRun,
    output_path: str | Path | None = None,
    *,
    show_all_nodes: bool = True,
) -> None:
    import matplotlib.pyplot as plt

    _configure_matplotlib()

    config = run.config
    path = run.path_points
    numerical_contact = run.metrics.numerical_contact
    analytic_contact = run.metrics.analytic_contact

    fig, ax = plt.subplots(figsize=(10.5, 5.2), facecolor="white")
    if show_all_nodes:
        x_nodes = [point[0] for point in run.mesh.graph.points]
        y_nodes = [point[1] for point in run.mesh.graph.points]
        ax.scatter(x_nodes, y_nodes, s=5, color="0.72", alpha=0.55, linewidths=0)

    ax.axhline(config.mirror_y, color="black", lw=1.5, label="mirror")
    ax.plot(
        [config.source[0], analytic_contact[0], config.target[0]],
        [config.source[1], analytic_contact[1], config.target[1]],
        color="#377eb8",
        lw=1.8,
        ls="--",
        label="analytic path",
        zorder=4,
    )
    ax.plot(
        [point[0] for point in path],
        [point[1] for point in path],
        color="#d62728",
        lw=2.1,
        marker="o",
        ms=3.2,
        label="Moser-Dijkstra path",
        zorder=5,
    )
    ax.scatter(*config.source, s=55, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*config.target, s=55, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*numerical_contact, s=55, color="#d62728", zorder=8)
    ax.scatter(*analytic_contact, s=70, marker="x", color="#377eb8", zorder=8)

    ax.annotate(r"$A$", config.source, xytext=(-14, 8), textcoords="offset points")
    ax.annotate(r"$B$", config.target, xytext=(7, 7), textcoords="offset points")
    ax.annotate(
        r"$P_h$",
        numerical_contact,
        xytext=(-24, 11),
        textcoords="offset points",
        color="#d62728",
    )

    ax.set(
        title="Plane-mirror benchmark",
        xlabel=r"$x$",
        ylabel=r"$y$",
        xlim=(config.domain.xmin, config.domain.xmax),
        ylim=(config.domain.ymin - 0.15, config.domain.ymax),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return _finish_figure(fig, output_path)


def plot_plane_mirror_functional(
    run: PlaneMirrorRun,
    output_path: str | Path | None = None,
) -> None:
    import math
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    config = run.config

    discrete = sorted(
        (
            run.mesh.graph.points[sample.node_id][0],
            sample.value,
        )
        for sample in run.solution.surface_functional
    )
    sample_count = 1200
    analytic_x = [
        config.domain.xmin
        + index * config.domain.width / (sample_count - 1)
        for index in range(sample_count)
    ]
    analytic_l = [
        config.refractive_index
        * (
            math.hypot(x - config.source[0], config.mirror_y - config.source[1])
            + math.hypot(x - config.target[0], config.mirror_y - config.target[1])
        )
        for x in analytic_x
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.0), facecolor="white")
    ax.plot(analytic_x, analytic_l, color="#377eb8", lw=2.0, label="analytic functional")
    ax.plot(
        [item[0] for item in discrete],
        [item[1] for item in discrete],
        color="#d62728",
        lw=1.2,
        marker="o",
        ms=2.3,
        label="graph distance functional",
    )
    ax.axvline(run.metrics.analytic_contact[0], color="#377eb8", lw=1.0, ls="--")
    ax.axvline(run.metrics.numerical_contact[0], color="#d62728", lw=1.0, ls=":")
    ax.set(
        title="Continuous and discrete constrained Fermat functionals",
        xlabel=r"mirror coordinate $x_P$",
        ylabel=r"$L(P)$",
    )
    ax.grid(color="0.9", lw=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _finish_figure(fig, output_path)


def plot_flat_refraction_geometry(
    run: FlatRefractionRun,
    output_path: str | Path | None = None,
    *,
    show_all_nodes: bool = True,
) -> None:

    import matplotlib.pyplot as plt

    _configure_matplotlib()
    config = run.config
    path = run.path_points
    numerical_contact = run.metrics.numerical_contact
    continuous_contact = run.metrics.continuous_contact

    fig, ax = plt.subplots(figsize=(10.2, 6.0), facecolor="white")
    ax.axhspan(
        config.interface_y,
        config.domain.ymax,
        color="#deebf7",
        alpha=0.55,
        zorder=0,
    )
    ax.axhspan(
        config.domain.ymin,
        config.interface_y,
        color="#fee6ce",
        alpha=0.55,
        zorder=0,
    )
    if show_all_nodes:
        x_nodes = [point[0] for point in run.mesh.graph.points]
        y_nodes = [point[1] for point in run.mesh.graph.points]
        ax.scatter(x_nodes, y_nodes, s=4, color="0.70", alpha=0.42, linewidths=0)

    ax.axhline(config.interface_y, color="black", lw=1.6, label="interface")
    ax.plot(
        [config.source[0], continuous_contact[0], config.target[0]],
        [config.source[1], continuous_contact[1], config.target[1]],
        color="#377eb8",
        lw=2.0,
        ls="--",
        label="continuous Snell ray",
        zorder=4,
    )
    ax.plot(
        [point[0] for point in path],
        [point[1] for point in path],
        color="#d62728",
        lw=2.1,
        marker="o",
        ms=3.0,
        label="Moser-Dijkstra ray",
        zorder=5,
    )
    ax.plot(
        [numerical_contact[0], numerical_contact[0]],
        [config.interface_y - 1.0, config.interface_y + 1.0],
        color="0.25",
        lw=1.0,
        ls=":",
        label="surface normal",
        zorder=3,
    )
    ax.scatter(*config.source, s=58, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*config.target, s=58, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*numerical_contact, s=58, color="#d62728", zorder=8)
    ax.scatter(*continuous_contact, s=72, marker="x", color="#377eb8", zorder=8)

    ax.annotate(r"$A$", config.source, xytext=(-14, 8), textcoords="offset points")
    ax.annotate(r"$B$", config.target, xytext=(7, -16), textcoords="offset points")
    ax.annotate(
        r"$P_h$",
        numerical_contact,
        xytext=(-25, 10),
        textcoords="offset points",
        color="#d62728",
    )
    ax.text(
        config.domain.xmin + 0.35,
        config.domain.ymax - 0.5,
        rf"$n_{{\rm above}}={config.index_above:g}$",
        color="#24527a",
    )
    ax.text(
        config.domain.xmin + 0.35,
        config.domain.ymin + 0.45,
        rf"$n_{{\rm below}}={config.index_below:g}$",
        color="#8c4a17",
    )
    ax.set(
        title="Flat-interface refraction benchmark",
        xlabel=r"$x$",
        ylabel=r"$y$",
        xlim=(config.domain.xmin, config.domain.xmax),
        ylim=(config.domain.ymin, config.domain.ymax),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return _finish_figure(fig, output_path)


def plot_flat_refraction_functional(
    run: FlatRefractionRun,
    output_path: str | Path | None = None,
) -> None:

    import math
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    config = run.config

    discrete = sorted(
        (run.mesh.graph.points[sample.node_id][0], sample.value)
        for sample in run.solution.surface_functional
    )
    sample_count = 1200
    continuous_x = [
        config.domain.xmin
        + index * config.domain.width / (sample_count - 1)
        for index in range(sample_count)
    ]
    continuous_l = [
        config.source_index
        * math.hypot(x - config.source[0], config.interface_y - config.source[1])
        + config.target_index
        * math.hypot(x - config.target[0], config.interface_y - config.target[1])
        for x in continuous_x
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.0), facecolor="white")
    ax.plot(
        continuous_x,
        continuous_l,
        color="#377eb8",
        lw=2.0,
        label="continuous functional",
    )
    ax.plot(
        [item[0] for item in discrete],
        [item[1] for item in discrete],
        color="#d62728",
        lw=1.2,
        marker="o",
        ms=2.3,
        label="graph distance functional",
    )
    ax.axvline(run.metrics.continuous_contact[0], color="#377eb8", lw=1.0, ls="--")
    ax.axvline(run.metrics.numerical_contact[0], color="#d62728", lw=1.0, ls=":")
    ax.set(
        title="Continuous and discrete Snell functionals",
        xlabel=r"interface coordinate $x_P$",
        ylabel=r"$L(P)$",
    )
    ax.grid(color="0.9", lw=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _finish_figure(fig, output_path)


def plot_tilted_refraction_geometry(
    run: TiltedRefractionRun,
    output_path: str | Path | None = None,
    *,
    show_all_nodes: bool = True,
) -> None:

    import matplotlib.pyplot as plt
    import numpy as np

    _configure_matplotlib()
    config = run.config
    interface = config.interface
    path = run.path_points
    numerical_contact = run.metrics.numerical_contact
    continuous_contact = run.metrics.continuous_contact

    x_values = np.linspace(config.domain.xmin, config.domain.xmax, 260)
    y_values = np.linspace(config.domain.ymin, config.domain.ymax, 220)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    normal_x, normal_y = interface.unit_normal
    signed = (
        (x_grid - interface.point[0]) * normal_x
        + (y_grid - interface.point[1]) * normal_y
    )

    fig, ax = plt.subplots(figsize=(9.5, 7.0), facecolor="white")
    ax.contourf(
        x_grid,
        y_grid,
        signed,
        levels=(-1e6, 0.0, 1e6),
        colors=("#fee6ce", "#deebf7"),
        alpha=0.55,
        zorder=0,
    )
    if show_all_nodes:
        ordinary = [
            point
            for point in run.mesh.graph.points
            if abs(interface.signed_distance(point)) > 1e-10
        ]
        surface = [run.mesh.graph.points[node_id] for node_id in run.interface_nodes]
        ax.scatter(
            [point[0] for point in ordinary],
            [point[1] for point in ordinary],
            s=4,
            color="0.72",
            alpha=0.35,
            linewidths=0,
        )
        ax.scatter(
            [point[0] for point in surface],
            [point[1] for point in surface],
            s=7,
            color="#6a3d9a",
            alpha=0.65,
            linewidths=0,
            label="inserted interface nodes",
            zorder=3,
        )

    line_endpoints = interface.rectangle_intersections(config.domain)
    ax.plot(
        [point[0] for point in line_endpoints],
        [point[1] for point in line_endpoints],
        color="black",
        lw=1.6,
        label="tilted interface",
        zorder=2,
    )
    ax.plot(
        [config.source[0], continuous_contact[0], config.target[0]],
        [config.source[1], continuous_contact[1], config.target[1]],
        color="#377eb8",
        lw=2.0,
        ls="--",
        label="continuous Snell ray",
        zorder=4,
    )
    ax.plot(
        [point[0] for point in path],
        [point[1] for point in path],
        color="#d62728",
        lw=2.1,
        marker="o",
        ms=3.0,
        label="conforming Moser-Dijkstra ray",
        zorder=5,
    )
    normal_segment = (
        (
            numerical_contact[0] - normal_x,
            numerical_contact[1] - normal_y,
        ),
        (
            numerical_contact[0] + normal_x,
            numerical_contact[1] + normal_y,
        ),
    )
    ax.plot(
        [point[0] for point in normal_segment],
        [point[1] for point in normal_segment],
        color="0.25",
        lw=1.0,
        ls=":",
        label="surface normal",
        zorder=3,
    )
    ax.scatter(*config.source, s=58, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*config.target, s=58, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*numerical_contact, s=58, color="#d62728", zorder=8)
    ax.scatter(*continuous_contact, s=72, marker="x", color="#377eb8", zorder=8)
    ax.annotate(r"$A$", config.source, xytext=(-14, 8), textcoords="offset points")
    ax.annotate(r"$B$", config.target, xytext=(7, -16), textcoords="offset points")
    ax.annotate(
        r"$P_h$",
        numerical_contact,
        xytext=(-25, 10),
        textcoords="offset points",
        color="#d62728",
    )
    ax.set(
        title=rf"Tilted-interface benchmark ($\phi={config.interface_angle_deg:g}^\circ$)",
        xlabel=r"$x$",
        ylabel=r"$y$",
        xlim=(config.domain.xmin, config.domain.xmax),
        ylim=(config.domain.ymin, config.domain.ymax),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    return _finish_figure(fig, output_path)


def plot_tilted_refraction_functional(
    run: TiltedRefractionRun,
    output_path: str | Path | None = None,
) -> None:

    import matplotlib.pyplot as plt

    _configure_matplotlib()
    config = run.config
    interface = config.interface
    endpoints = interface.rectangle_intersections(config.domain)
    limits = sorted(interface.tangential_coordinate(point) for point in endpoints)
    discrete = sorted(
        (
            interface.tangential_coordinate(run.mesh.graph.points[sample.node_id]),
            sample.value,
        )
        for sample in run.solution.surface_functional
    )
    sample_count = 1200
    continuous_u = [
        limits[0] + index * (limits[1] - limits[0]) / (sample_count - 1)
        for index in range(sample_count)
    ]
    continuous_l = []
    for coordinate in continuous_u:
        point = interface.point_at(coordinate)
        continuous_l.append(
            config.source_index
            * ((point[0] - config.source[0]) ** 2 + (point[1] - config.source[1]) ** 2)
            ** 0.5
            + config.target_index
            * ((point[0] - config.target[0]) ** 2 + (point[1] - config.target[1]) ** 2)
            ** 0.5
        )

    continuous_contact_u = interface.tangential_coordinate(
        run.metrics.continuous_contact
    )
    numerical_contact_u = interface.tangential_coordinate(run.metrics.numerical_contact)
    fig, ax = plt.subplots(figsize=(9.2, 5.0), facecolor="white")
    ax.plot(
        continuous_u,
        continuous_l,
        color="#377eb8",
        lw=2.0,
        label="continuous functional",
    )
    ax.plot(
        [item[0] for item in discrete],
        [item[1] for item in discrete],
        color="#d62728",
        lw=1.2,
        marker="o",
        ms=2.3,
        label="conforming graph functional",
    )
    ax.axvline(continuous_contact_u, color="#377eb8", lw=1.0, ls="--")
    ax.axvline(numerical_contact_u, color="#d62728", lw=1.0, ls=":")
    ax.set(
        title="Continuous and discrete tilted-interface functionals",
        xlabel=r"interface coordinate $u_P$",
        ylabel=r"$L(P)$",
    )
    ax.grid(color="0.9", lw=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _finish_figure(fig, output_path)


def plot_curved_refraction_geometry(
    run: CurvedRefractionRun,
    output_path: str | Path | None = None,
    *,
    show_all_nodes: bool = True,
) -> None:

    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle as CirclePatch

    _configure_matplotlib()
    config = run.config
    interface = config.interface
    numerical_contact = run.metrics.numerical_contact
    continuous_contact = run.metrics.continuous_contact

    fig, ax = plt.subplots(figsize=(9.5, 7.2), facecolor="white")
    ax.set_facecolor("#deebf7")
    ax.add_patch(
        CirclePatch(
            interface.center,
            interface.radius,
            facecolor="#fee6ce",
            edgecolor="black",
            linewidth=1.6,
            alpha=0.66,
            label=rf"inside, $n={config.index_inside:g}$",
            zorder=0,
        )
    )
    if show_all_nodes:
        surface_set = set(run.interface_nodes)
        ordinary = [
            point
            for node_id, point in enumerate(run.mesh.graph.points)
            if node_id not in surface_set
        ]
        surface = [run.mesh.graph.points[node_id] for node_id in run.interface_nodes]
        ax.scatter(
            [point[0] for point in ordinary],
            [point[1] for point in ordinary],
            s=4,
            color="0.70",
            alpha=0.32,
            linewidths=0,
        )
        ax.scatter(
            [point[0] for point in surface],
            [point[1] for point in surface],
            s=7,
            color="#6a3d9a",
            alpha=0.70,
            linewidths=0,
            label="inserted circle nodes",
            zorder=3,
        )

    for index, contact in enumerate(run.metrics.stationary_contacts):
        continuous_path = (config.source, contact, config.target)
        ax.plot(
            [point[0] for point in continuous_path],
            [point[1] for point in continuous_path],
            color="#377eb8", lw=2.0, ls="--",
            alpha=1.0 if index == 0 else 0.5,
            label="stationary one-refraction ray(s)" if index == 0 else None,
            zorder=6,
        )
    ax.plot(
        [point[0] for point in run.path_points],
        [point[1] for point in run.path_points],
        color="#d62728",
        lw=2.1,
        marker="o",
        ms=3.0,
        label="Moser-Dijkstra graph path",
        zorder=5,
    )
    normal_x, normal_y = interface.normal(numerical_contact)
    ax.plot(
        [numerical_contact[0] - normal_x, numerical_contact[0] + normal_x],
        [numerical_contact[1] - normal_y, numerical_contact[1] + normal_y],
        color="0.25",
        lw=1.0,
        ls=":",
        label="local normal",
        zorder=3,
    )
    ax.scatter(*config.source, s=58, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*config.target, s=58, facecolor="white", edgecolor="black", zorder=7)
    ax.scatter(*numerical_contact, s=58, color="#d62728", zorder=8)
    if continuous_contact is not None:
        ax.scatter(*continuous_contact, s=72, marker="x", color="#377eb8", zorder=8)
    ax.annotate(r"$A$", config.source, xytext=(-14, 8), textcoords="offset points")
    ax.annotate(r"$B$", config.target, xytext=(7, -16), textcoords="offset points")
    ax.annotate(
        r"$P_h$",
        numerical_contact,
        xytext=(-28, 11),
        textcoords="offset points",
        color="#d62728",
    )
    ax.text(
        config.domain.xmin + 0.32,
        config.domain.ymax - 0.48,
        rf"outside $n={config.index_outside:g}$",
        color="#24527a",
    )
    ax.set(
        title=("Circular interface: " + run.metrics.comparison_status.replace("_", " ")),
        xlabel=r"$x$",
        ylabel=r"$y$",
        xlim=(config.domain.xmin, config.domain.xmax),
        ylim=(config.domain.ymin, config.domain.ymax),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return _finish_figure(fig, output_path)


def plot_curved_refraction_functional(
    run: CurvedRefractionRun,
    output_path: str | Path | None = None,
) -> None:

    import math
    import matplotlib.pyplot as plt

    _configure_matplotlib()
    config = run.config
    interface = config.interface
    sample_count = 1441
    angles = [
        -math.pi + index * 2.0 * math.pi / (sample_count - 1)
        for index in range(sample_count)
    ]
    outside_endpoint = (
        config.source
        if interface.signed_distance(config.source) > 0.0
        else config.target
    )
    continuous_l = []
    for angle in angles:
        point = interface.point_at(angle)
        if not interface.outside_chord_is_admissible(outside_endpoint, point):
            continuous_l.append(float("nan"))
            continue
        continuous_l.append(
            config.source_index
            * math.hypot(point[0] - config.source[0], point[1] - config.source[1])
            + config.target_index
            * math.hypot(point[0] - config.target[0], point[1] - config.target[1])
        )
    discrete = sorted(
        (
            math.degrees(interface.angle_of(run.mesh.graph.points[sample.node_id])),
            sample.value,
        )
        for sample in run.solution.surface_functional
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.0), facecolor="white")
    ax.plot(
        [math.degrees(angle) for angle in angles],
        continuous_l,
        color="#377eb8",
        lw=2.0,
        label="two-segment cost on visible arc (not all points are rays)",
    )
    ax.plot(
        [item[0] for item in discrete],
        [item[1] for item in discrete],
        color="#d62728",
        lw=1.0,
        marker="o",
        ms=2.2,
        label="circle-conforming graph functional",
    )
    for contact in run.metrics.stationary_contacts:
        ax.axvline(
            math.degrees(interface.angle_of(contact)),
            color="#377eb8", lw=1.0, ls="--",
        )
    ax.axvline(
        math.degrees(interface.angle_of(run.metrics.numerical_contact)),
        color="#d62728",
        lw=1.0,
        ls=":",
    )
    ax.set(
        title=("Stationary rays: " + str(run.metrics.stationary_ray_count)
               + "; graph and two-segment costs"),
        xlabel=r"polar contact angle $\varphi_P$ (degrees)",
        ylabel=r"$L(P)$",
        xlim=(-180.0, 180.0),
    )
    ax.grid(color="0.9", lw=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    return _finish_figure(fig, output_path)






def _finish_figure(figure, output_path):
    if output_path is not None:
        import matplotlib.pyplot as plt
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
    return figure
