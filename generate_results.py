from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from fermat_optics.api import available_cases, make_config, run_case, case_record
from fermat_optics.geometry import Circle, Rectangle
from fermat_optics.sphere_reference import sphere_transmission_rays, sphere_stationarity


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def reduced(record):
    m = record['metrics']
    local = m.get('local_snell_max', m.get('local_snell_residual_normalized'))
    macro = m.get('macro_snell_max', m.get('macro_snell_residual_normalized'))
    if 'entry' in m:
        local = max(m[k]['local_snell_residual_normalized'] for k in ('entry', 'exit'))
        macro = max(m[k]['macro_snell_residual_normalized'] for k in ('entry', 'exit'))
    return dict(id=record['id'], case=record['case'], h=record['config']['cell_size'],
        q=record['config']['interior_points_per_side'],
        opl=m['numerical_optical_path'], ref=m.get('continuous_optical_path', m.get('analytic_optical_path')),
        error=m.get('relative_optical_path_error'),
        contact=m.get('maximum_contact_error', m.get('contact_error')),
        local=local, macro=macro, reflection_local=m.get('local_angle_residual_deg'),
        reflection_macro=m.get('macro_angle_residual_deg'),
        hausdorff=m.get('approximate_path_hausdorff'),
        nodes=m.get('staged_graph_nodes', m.get('graph_nodes')),
        edges=m.get('staged_graph_edges', m.get('graph_edges')),
        status=m.get('comparison_status', 'analytic_benchmark'))


def circle_mesh_diagnostic():
    circle = Circle((0.2, -0.1), 2.35)
    cell = Rectangle(0.0, 0.25, 2.0, 2.25)
    diagnostic = dict(circle=asdict(circle), cell=asdict(cell),
                      intersections=circle.rectangle_intersections(cell))
    diagnostic['arcs'] = circle.arc_intervals_in_rectangle(cell)
    diagnostic['nodes'] = circle.arc_points_in_rectangle(cell, 8)
    diagnostic['status'] = 'resolved'
    assert len(diagnostic['intersections']) == 3
    assert len(diagnostic['arcs']) == 1
    assert any(math.dist(point, (.2, 2.25)) < 1e-12 for point in diagnostic['nodes'])
    return diagnostic


def main():
    import numpy, scipy, matplotlib
    data_dir = ROOT / 'data'
    data_dir.mkdir(exist_ok=True)
    records = {}
    cache = {}
    started = perf_counter()

    def calculate(identifier, name, config=None):
        config = make_config(name) if config is None else config
        key = (name, json.dumps(asdict(config), sort_keys=True))
        if key not in cache:
            run = run_case(name, config)
            record = case_record(name, run)
            if name == 'parabola':
                record['stationary_rays'] = list(run.references)
            record['endpoints'] = [list(config.source), list(config.target)]
            record['domain'] = asdict(config.domain)
            cache[key] = record
        record = dict(cache[key], id=identifier)
        records[identifier] = record
        write_json(data_dir / f'{identifier}.json', record)
        print(identifier, reduced(record)['status'], flush=True)
        return record

    baseline = []
    for name in available_cases():
        baseline.append(calculate(name, name)['id'])

    sweep = []
    for name in available_cases():
        if name == 'sphere':
            continue
        initial = make_config(name)
        fixed_domain = asdict(initial.domain)
        for h in (1.0, 0.5, 0.25):
            for q in (1, 3, 7):
                cfg = replace(initial, cell_size=h, interior_points_per_side=q)
                assert asdict(cfg.domain) == fixed_domain, (name, h, q)
                identifier = f'sweep_{name}_h{h:g}_q{q}'
                sweep.append(calculate(identifier, name, cfg)['id'])

    ensemble = []
    for name in ('mirror', 'flat'):
        for h in (1.0, 0.5):
            for q in (3, 7):
                for angle in (20, 40, 60):
                    theta = math.radians(angle)
                    theta2 = theta if name == 'mirror' else math.asin(math.sin(theta) / 1.5)
                    for shift in (0., .13, .37, .71):
                        cfg = make_config(name, h=h, q=q,
                            source=(shift - 2*math.tan(theta), 2.),
                            target=(shift + 3*math.tan(theta2), 3. if name == 'mirror' else -3.))
                        identifier = f'ensemble_{name}_h{h:g}_q{q}_a{angle}_s{shift:g}'
                        r = calculate(identifier, name, cfg)
                        r['designed_contact'] = [shift, 0.]
                        r['designed_angle_deg'] = angle
                        write_json(data_dir / f'{identifier}.json', r)
                        ensemble.append(identifier)

    controls = []
    controls.append(calculate('circle_tangent', 'circle', make_config('circle',
        source=(-1., 4.), target=(2., 1.), domain=Rectangle(-4., 5., -4., 6.), q=20))['id'])
    for identifier, source, target in (
        ('prism_lower_left', (3., 5.), (-3., -4.)),
        ('prism_vertex', (-5., 1.), (0., -3.)),
    ):
        controls.append(calculate(identifier, 'prism', make_config('prism', source=source, target=target))['id'])
    controls.append(calculate('lens_sharp', 'lens_convex', make_config('lens_convex', curvature=.25))['id'])
    sphere_sweep = []
    for h in (1., .5, .25):
        for q in (3, 7):
            identifier = f'sphere_limit_h{h:g}_q{q}'
            sphere_sweep.append(calculate(identifier, 'sphere', make_config('sphere', h=h, q=q))['id'])

    cfg = make_config('sphere')
    reference_checks = []
    for samples in (4097, 8193, 16385):
        rays = sphere_transmission_rays(cfg.source, cfg.target, cfg.interface,
            cfg.index_outside, cfg.index_inside, samples=samples)
        values = []
        for ray in rays:
            angles = numpy.array([ray.entry_angle, ray.exit_angle])
            def gradient(z):
                return numpy.array(sphere_stationarity(cfg.source, cfg.target,
                    cfg.interface.point_at(z[0]), cfg.interface.point_at(z[1]),
                    cfg.interface, cfg.index_outside, cfg.index_inside)) * cfg.radius * max(cfg.index_inside, cfg.index_outside)
            eps = 1e-5
            hessian = numpy.column_stack([(gradient(angles + eps*numpy.eye(2)[j]) - gradient(angles - eps*numpy.eye(2)[j]))/(2*eps) for j in (0,1)])
            values.append(dict(asdict(ray), hessian_eigenvalues=numpy.linalg.eigvalsh((hessian+hessian.T)/2).tolist()))
        reference_checks.append(dict(samples=samples, rays=values))
    write_json(data_dir/'sphere_reference_check.json', reference_checks)
    write_json(data_dir/'circle_mesh_diagnostic.json', circle_mesh_diagnostic())

    rows = [reduced(r) for r in records.values()]
    with (data_dir/'runs.csv').open('w', newline='', encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    manifest = dict(baseline=baseline, sweep=sweep, ensemble=ensemble, controls=controls,
        sphere_sweep=sphere_sweep, unique_solver_calls=len(cache), recorded_runs=len(records),
        failed_runs=[key for key, value in records.items() if 'failure' in value],
        experiment_seconds=perf_counter()-started,
        code_version='0.13.2', python=platform.python_version(),
        numpy=numpy.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
        main_h_values=[1.,.5,.25], main_q_values=[1,3,7],
        ensemble_angles_deg=[20,40,60], ensemble_shifts=[0.,.13,.37,.71],
        paths_are_unsmoothed=True,
        source_hashes={str(p.relative_to(ROOT/'code')):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT/'code').rglob('*.py'))})
    write_json(data_dir/'manifest.json', manifest)
    print('COMPLETED', manifest['recorded_runs'], 'records;', manifest['unique_solver_calls'], 'unique solver calls', flush=True)


if __name__ == '__main__':
    main()
