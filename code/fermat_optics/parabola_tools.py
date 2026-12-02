from dataclasses import replace
from pathlib import Path
import csv
import json
import math
import platform
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from .parabola_geometry import ParabolicInterface
from .parabola_reference import parabola_fermat_values, parabola_direct_path_is_admissible
from .problems.parabolic_refraction import ParabolicRefractionConfig, run_parabolic_refraction, parabola_summary

PARABOLA_STATUS_MESSAGES = {
    'same_route_class_comparison': 'Можно сопоставлять с найденным локальным минимумом; точность проверяем по нескольким метрикам.',
    'stationary_reference_not_found': 'Допустимый стационарный луч не найден или поиск отключён. Это не доказательство отсутствия лучей.',
    'contact_requires_detour': 'Прямые ветви A–P–B недопустимы: графовый путь делает обход.',
    'below_found_stationary_branch': 'Граф дешевле найденной стационарной ветви; разность не обозначена как ошибка этого луча.',
    'reference_not_a_local_minimum': 'Найденная стационарная ветвь не является локальным минимумом.',
    'different_route_class': 'Есть дополнительные контакты или переходы; это другой класс пути.',
    'computational_boundary_near': 'Путь близок к краю вычислительной области: расширьте границы для проверки.',
}


def parabola_record(run, case='current'):
    record = parabola_summary(run)
    record['case'] = case
    c, d = run.config, run.mesh.spec.domain
    direct = []
    for x in np.linspace(d.xmin, d.xmax, 1001):
        p = c.interface.point_at(x)
        visible = d.contains(p) and parabola_direct_path_is_admissible(c.source, c.target, c.interface, p)
        value = parabola_fermat_values(x, c.source, c.target, c.interface, c.source_index, c.target_index)[0] if visible else None
        direct.append(dict(x=float(x), value=value))
    record['direct_functional'] = direct
    record['versions'] = dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__)
    return record


def plot_saved_parabola(record_or_path, show_interface_nodes=True):
    record = json.loads(Path(record_or_path).read_text(encoding='utf-8')) if isinstance(record_or_path, (str, Path)) else record_or_path
    c, m, d = record['config'], record['metrics'], record['domain']
    curve = ParabolicInterface(c['coefficient'], tuple(c['vertex']))
    fig, (ax, functional) = plt.subplots(1, 2, figsize=(11, 7), gridspec_kw={'width_ratios': [1.05, 1]})
    xs = np.linspace(d['xmin'], d['xmax'], 1001)
    ys = np.array([curve.y_at(x) for x in xs])
    ax.fill_between(xs, d['ymin'], np.clip(ys, d['ymin'], d['ymax']), color='#f3e1c7', label=f"below: n={c['index_below']:g}")
    ax.fill_between(xs, np.clip(ys, d['ymin'], d['ymax']), d['ymax'], color='#e1eff8', label=f"above: n={c['index_above']:g}")
    visible_y = np.where((ys >= d['ymin']) & (ys <= d['ymax']), ys, np.nan)
    ax.plot(xs, visible_y, color='#51565e', lw=1.4)
    if show_interface_nodes:
        nodes = np.asarray(record['surface_nodes'])
        if len(nodes): ax.scatter(nodes[:, 0], nodes[:, 1], s=5, color='#717781', alpha=.35)
    for i, ref in enumerate(record['stationary_rays']):
        p = np.asarray(ref['path'])
        ax.plot(p[:, 0], p[:, 1], '--', lw=2.1, color='#247caf', alpha=1 if i == 0 else .5,
                label=f"Stationary ({ref['stationary_type']})")
    path = np.asarray(record['path'])
    ax.plot(path[:, 0], path[:, 1], '.-', color='#c62e3f', lw=1.8, ms=3.5, label='Moser–Dijkstra edges')
    for contact in m['contacts']:
        p = contact['point']; normal = curve.normal(p)
        ax.plot(*p, 'o', color='#c62e3f', ms=6)
        ax.plot([p[0]-.6*normal[0], p[0]+.6*normal[0]], [p[1]-.6*normal[1], p[1]+.6*normal[1]], ':', color='#494d55', lw=1)
    for p, label in ((c['source'], 'A'), (c['target'], 'B')):
        ax.plot(*p, 'ko', ms=5)
        ax.annotate(label, p, xytext=(7, 7), textcoords='offset points')
    ax.set(xlim=(d['xmin'], d['xmax']), ylim=(d['ymin'], d['ymax']), xlabel='x', ylabel='y', title='Actual graph path and local normal')
    ax.set_aspect('equal', adjustable='box')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=8)
    raw = record['direct_functional']
    functional.plot([v['x'] for v in raw], [np.nan if v['value'] is None else v['value'] for v in raw], '--', color='#247caf', lw=1.8, label='L: admissible straight legs')
    samples = sorted(record['surface_functional'], key=lambda v: v['point'][0])
    if samples:
        functional.plot([v['point'][0] for v in samples], [v['value'] for v in samples], '.-', ms=2, lw=1, color='#c62e3f', label='F_h: graph distance sum')
        p = m['numerical_contact']
        if p is not None: functional.plot(p[0], m['numerical_optical_path'], 's', color='#c62e3f', ms=7, label='Chosen graph contact')
    else:
        functional.text(.03, .97, 'Free mode: no one-contact F_h', transform=functional.transAxes, va='top', fontsize=9)
    for i, ref in enumerate(record['stationary_rays']):
        functional.plot(ref['contact'][0], ref['opl'], '*', color='#247caf', ms=10, label='Stationary contacts' if i == 0 else None)
    functional.set(xlabel='Contact coordinate x', ylabel='Optical length', title='Two distinct path families', xlim=(d['xmin'], d['xmax']))
    functional.legend(loc='best', fontsize=8)
    for axis in (ax, functional): axis.grid(alpha=.2)
    fig.suptitle(f"{record['case']} | h={c['cell_size']:g}, q={c['interior_points_per_side']} | {c['mode']}\n{m['comparison_status']}", fontsize=11)
    fig.tight_layout(rect=(0, .10, 1, .94))
    return fig


def print_parabola_report(run):
    m, c = run.metrics, run.config
    print(f'Общий Moser–Dijkstra: h={c.cell_size:g}, q={c.interior_points_per_side}; mode={c.mode}')
    print('Статус:', m['comparison_status'])
    print(PARABOLA_STATUS_MESSAGES[m['comparison_status']])
    print('OPL графа / эталона:', m['numerical_optical_path'], '/', m['continuous_optical_path'])
    print('Контакт графа / эталона:', m['numerical_contact'], '/', m['continuous_contact'])
    print('Относительная ошибка OPL:', m['relative_optical_path_error'])
    print('Ошибка контакта:', m['contact_error'])
    print('Локальный / макроостаток Снеллиуса:', m['local_snell_max'], '/', m['macro_snell_residual_normalized'])
    print('Контактов / переходов:', m['contact_count'], '/', m['crossing_count'])
    print('Найдено стационарных ветвей:', m['reference_count'])
    print('Узлов / рёбер:', m['graph_nodes'], '/', m['graph_edges'])


def run_parabola_demo(config=ParabolicRefractionConfig(), output_directory='parabola_results', show_interface_nodes=True):
    run = run_parabolic_refraction(config)
    folder = Path(output_directory); folder.mkdir(parents=True, exist_ok=True)
    record = parabola_record(run)
    (folder/'current.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print_parabola_report(run)
    fig = plot_saved_parabola(record, show_interface_nodes)
    fig.savefig(folder/'current.png', dpi=160)
    plt.show(); plt.close(fig)
    return run


def run_parabola_experiments(output_directory='parabola_results'):
    folder = Path(output_directory); folder.mkdir(parents=True, exist_ok=True)
    base = ParabolicRefractionConfig()
    cases = [('regular', replace(base, cell_size=h, interior_points_per_side=q))
             for h in (1., .5, .25) for q in (1, 3, 7)]
    no_ray = replace(base, source=(0., 1.), target=(2., 3.8), index_above=1.5, index_below=1.)
    cases.extend([('free_original_geometry', replace(base, mode='free')),
                  ('no_stationary', no_ray), ('no_stationary_free', replace(no_ray, mode='free')),
                  ('multiple_stationary', replace(base, source=(-1., 2.), index_above=1.5, index_below=1.))])
    columns = ['case', 'h', 'q', 'mode', 'comparison_status', 'numerical_optical_path', 'continuous_optical_path',
        'graph_reference_relative_gap', 'relative_optical_path_error', 'contact_error', 'local_snell_max',
        'macro_snell_residual_normalized', 'approximate_path_hausdorff', 'contact_count', 'crossing_count',
        'straight_legs_admissible', 'near_box', 'reference_count', 'reference_type', 'graph_nodes', 'graph_edges',
        'build_seconds', 'solve_seconds', 'reference_seconds']
    records, rows = [], []
    for i, (name, config) in enumerate(cases, 1):
        run = run_parabolic_refraction(config)
        records.append(parabola_record(run, name))
        row = dict(case=name, h=config.cell_size, q=config.interior_points_per_side, mode=config.mode)
        row.update({k: run.metrics[k] for k in columns if k not in row})
        rows.append(row)
        print(f"{i}/{len(cases)} {name}: h={config.cell_size:g}, q={config.interior_points_per_side}, OPL={run.metrics['numerical_optical_path']:.9f}, {run.metrics['comparison_status']}", flush=True)
    with (folder/'parabola_experiments.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    (folder/'parabola_runs.json').write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for name in ('regular', 'no_stationary', 'multiple_stationary'):
        record = next(r for r in records if r['case'] == name and r['config']['cell_size'] == 1 and r['config']['interior_points_per_side'] == 7)
        fig = plot_saved_parabola(record); fig.savefig(folder/f'parabola_{name}.png', dpi=160); plt.close(fig)
    fig = plot_parabola_experiments(folder/'parabola_experiments.csv')
    fig.savefig(folder/'parabola_resolution_study.png', dpi=170); plt.close(fig)
    return records


def plot_parabola_experiments(csv_path):
    with Path(csv_path).open(encoding='utf-8', newline='') as stream: rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True)
    metrics = [('relative_optical_path_error', 100, 'Relative OPL error, %'),
               ('contact_error', 1, 'Contact position error'), ('local_snell_max', 1, 'Local Snell residual')]
    for q, color in ((1, '#82759d'), (3, '#279089'), (7, '#d6812c')):
        selected = sorted([r for r in rows if r['case'] == 'regular' and int(r['q']) == q], key=lambda r: float(r['h']), reverse=True)
        for ax, (key, scale, label) in zip(axes, metrics):
            ax.plot([float(r['h']) for r in selected], [float(r[key])*scale if r[key] else np.nan for r in selected], 'o-', color=color, label=f'q={q}')
            ax.set(title=label, xlabel='h decreases →', xlim=(1.04, .21), xticks=[1., .5, .25])
            ax.grid(alpha=.25)
    axes[0].legend(); fig.tight_layout()
    return fig
