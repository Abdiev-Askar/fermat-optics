from dataclasses import asdict, fields, is_dataclass, replace
from importlib import import_module
from pathlib import Path
import json


CASES = {
    "mirror": ("plane_mirror", "PlaneMirrorConfig", "run_plane_mirror", {}),
    "flat": ("flat_refraction", "FlatRefractionConfig", "run_flat_refraction", {}),
    "tilted": ("tilted_refraction", "TiltedRefractionConfig", "run_tilted_refraction", {}),
    "prism": ("prism_transmission", "PrismTransmissionConfig", "run_prism_transmission", {}),
    "circle": ("curved_refraction", "CurvedRefractionConfig", "run_curved_refraction", {}),
    "sphere": ("sphere_transmission", "SphereTransmissionConfig", "run_sphere_transmission",
               {"source": (-3.0, 1.0), "target": (3.0, -2.0)}),
    "parabola": ("parabolic_refraction", "ParabolicRefractionConfig", "run_parabolic_refraction", {}),
    "lens_convex": ("lens_transmission", "LensConfig", "run_lens", {"kind": "biconvex"}),
    "lens_concave": ("lens_transmission", "LensConfig", "run_lens", {"kind": "biconcave"}),
}


def available_cases():
    return tuple(CASES)


def _case_definition(name):
    if name not in CASES:
        raise ValueError(f"Unknown case {name!r}; choose from {', '.join(CASES)}.")
    module_name, config_name, solver_name, defaults = CASES[name]
    module = import_module(f".problems.{module_name}", __package__)
    return getattr(module, config_name), getattr(module, solver_name), defaults


def make_config(name, *, h=None, q=None, **parameters):
    config_type, _, defaults = _case_definition(name)
    parameters = {**defaults, **parameters}
    h_field = "cell_size"
    for alias, field, value in (("h", h_field, h), ("q", "interior_points_per_side", q)):
        if value is not None:
            if field in parameters:
                raise ValueError(f"Specify either {alias} or {field}, not both.")
            parameters[field] = value
    return config_type(**parameters)


def run_case(name, config=None, *, h=None, q=None, **parameters):
    config_type, solve, _ = _case_definition(name)
    if config is None:
        config = make_config(name, h=h, q=q, **parameters)
    else:
        if not isinstance(config, config_type):
            raise TypeError(f"{name} requires {config_type.__name__}.")
        if h is not None or q is not None or parameters:
            h_field = "cell_size"
            for alias, field, value in (("h", h_field, h), ("q", "interior_points_per_side", q)):
                if value is not None and field in parameters:
                    raise ValueError(f"Specify either {alias} or {field}, not both.")
            values = {field.name: getattr(config, field.name) for field in fields(config)}
            values.update(parameters)
            if h is not None:
                values.pop(h_field)
            if q is not None:
                values.pop("interior_points_per_side")
            config = make_config(name, h=h, q=q, **values)
    return solve(config)


def case_record(name, run):
    if name == "prism":
        from .problems.prism_transmission import prism_transmission_summary
        record = prism_transmission_summary(run)
    elif name in ("lens_convex", "lens_concave"):
        from .problems.lens_transmission import lens_summary
        record = lens_summary(run)
    elif name == "parabola":
        from .problems.parabolic_refraction import parabola_summary
        record = parabola_summary(run)
    elif name == "sphere":
        from .problems.sphere_transmission import sphere_summary
        record = sphere_summary(run)
    else:
        record = {
            "config": asdict(run.config),
            "metrics": asdict(run.metrics) if is_dataclass(run.metrics) else dict(run.metrics),
        }
        if hasattr(run, "reference"):
            ref = run.reference
            record["reference"] = asdict(ref) if is_dataclass(ref) else ref
    record = dict(record)
    record.update(case=name, architecture="shared_moser_dijkstra", path=run.path_points)
    record.setdefault("domain", asdict(run.mesh.spec.domain))
    return record


def plot_case(name, run):
    if name in ("mirror", "flat", "tilted", "circle"):
        from . import plotting
        prefix = {"mirror": "plane_mirror", "flat": "flat_refraction",
                  "tilted": "tilted_refraction", "circle": "curved_refraction"}[name]
        return [getattr(plotting, f"plot_{prefix}_geometry")(run),
                getattr(plotting, f"plot_{prefix}_functional")(run)]
    if name == "prism":
        from .prism_tools import plot_saved_prism
        return [plot_saved_prism(case_record(name, run))]
    if name in ("lens_convex", "lens_concave"):
        from .lens_tools import plot_saved_lens
        return [plot_saved_lens(case_record(name, run))]
    if name == "parabola":
        from .parabola_tools import parabola_record, plot_saved_parabola
        return [plot_saved_parabola(parabola_record(run))]
    if name == "sphere":
        from .sphere_tools import sphere_diagnostic_record, plot_saved_sphere
        return [plot_saved_sphere(sphere_diagnostic_record(run), show=False)]
    raise ValueError(f"Unknown case {name!r}.")


def save_case(name, run, output_directory, figures=()):
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = case_record(name, run)
    (directory / f"{name}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for i, figure in enumerate(figures, 1):
        figure.savefig(directory / f"{name}_{i}.png", dpi=180, bbox_inches="tight")
    return record


def run_example(name, config=None, *, h=None, q=None, show=True, plots=True,
                output_directory=None, **parameters):
    run = run_case(name, config, h=h, q=q, **parameters)
    figures = plot_case(name, run) if plots else []
    if output_directory is not None:
        save_case(name, run, output_directory, figures)
    metrics = case_record(name, run)["metrics"]
    print(name, "| OPL:", metrics.get("numerical_optical_path"),
          "| status:", metrics.get("comparison_status", metrics.get("reference_status", "benchmark")))
    if figures:
        import matplotlib.pyplot as plt
        if show:
            plt.show()
        else:
            for figure in figures:
                plt.close(figure)
    return run


def resolution_scan(name, config=None, *, h_values=(), q_values=()):
    config = make_config(name) if config is None else config
    h_field = "cell_size"
    rows = []
    for sweep, values in (("h", h_values), ("q", q_values)):
        for value in values:
            field = h_field if sweep == "h" else "interior_points_per_side"
            current = replace(config, **{field: value})
            run = run_case(name, current)
            rows.append({"case": name, "sweep": sweep, "h": getattr(current, h_field),
                         "h_coordinates": "physical",
                         "q": current.interior_points_per_side,
                         **case_record(name, run)["metrics"]})
    return rows
