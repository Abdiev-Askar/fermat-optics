from dataclasses import replace
from pathlib import Path
import csv
import json
import platform
import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt

from .problems.lens_transmission import LensConfig, run_lens, lens_summary
from .lens_geometry import ParabolicLens

LENS_STATUS_MESSAGES = {
    'same_route_class_comparison': 'Можно сравнивать с найденным локальным минимумом; это не доказательство сходимости.',
    'below_found_stationary_branch': 'Минимум графа дешевле найденного стационарного луча. Не считать его ошибкой этого луча.',
    'reference_not_a_local_minimum': 'Найденная стационарная ветвь не является локальным минимумом.',
    'different_route_class': 'Класс графового пути отличается от двух гладких преломлений.',
    'stationary_reference_not_found': 'Стационарная ветвь не найдена или её поиск отключён. Это не доказательство отсутствия луча.',
    'computational_boundary_near': 'Путь близок к краю расчётной области: проверьте больший margin.',
}


def lens_record(run, case='current'):
    result = lens_summary(run)
    result['case'] = case
    result['versions'] = dict(python=platform.python_version(), numpy=np.__version__,
                              scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    return result


def plot_saved_lens(record_or_path):
    if isinstance(record_or_path, (str, Path)):
        record = json.loads(Path(record_or_path).read_text(encoding='utf-8'))
    else:
        record = record_or_path
    c, m = record['config'], record['metrics']
    lens = ParabolicLens(c['curvature'], c['half_thickness'], c['semi_aperture'], c['kind'])
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(11, 7), gridspec_kw={'width_ratios': [1.1, 1]})
    xx = np.linspace(-lens.semi_aperture, lens.semi_aperture, 501)
    path = np.asarray(record['path'])
    for axis in (ax, detail):
        axis.set_facecolor('#edf4fa')
        axis.fill_between(xx, [lens.lower_y(x) for x in xx], [lens.upper_y(x) for x in xx],
                          color='#f2dfbd', alpha=.8, edgecolor='#4e5054', linewidth=1.)
        axis.plot([-lens.semi_aperture]*2, [lens.lower_y(-lens.semi_aperture), lens.upper_y(-lens.semi_aperture)], color='#4e5054')
        axis.plot([lens.semi_aperture]*2, [lens.lower_y(lens.semi_aperture), lens.upper_y(lens.semi_aperture)], color='#4e5054')
        for i, ref in enumerate(record['stationary_rays']):
            p = np.asarray(ref['path'])
            axis.plot(p[:, 0], p[:, 1], '--', color='#267fb2', alpha=1 if i == 0 else .45,
                      lw=2.2, label=f'Stationary reference ({ref["stationary_type"]})' if i == 0 else None)
        axis.plot(path[:, 0], path[:, 1], '.-', color='#c72536', lw=1.8, markersize=3.5, label='Moser–Dijkstra edges')
        for t in m['transitions']:
            axis.plot(*t['point'], 'o', color='#c72536', ms=6)
        for p, name in ((c['source'], 'A'), (c['target'], 'B')):
            axis.plot(*p, 'ko', ms=5)
            axis.annotate(name, p, xytext=(6, 6), textcoords='offset points')
        axis.set_aspect('equal', adjustable='box')
        axis.grid(alpha=.2)
        axis.set(xlabel='x', ylabel='y')
    d = record['domain']
    ax.set(xlim=(d['xmin'], d['xmax']), ylim=(d['ymin'], d['ymax']), title='Full path')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9)
    if m['transitions']:
        t = max(m['transitions'], key=lambda v: v['local_snell_residual_normalized'] or 0)
        center = t['point']
    elif m['contacts']:
        center = m['contacts'][0]['point']
    else:
        center = (0., 0.)
    extent = max(1.4*c['cell_size'], .6)
    detail.set(xlim=(center[0]-extent, center[0]+extent), ylim=(center[1]-extent, center[1]+extent),
               title='Contact detail: actual graph edges')
    fig.suptitle(f"{record.get('case', 'Lens')} | h={c['cell_size']:g}, q={c['interior_points_per_side']} | {c['mode']}\n"
                 f"{m['comparison_status']}", fontsize=11)
    fig.tight_layout(rect=(0, .06, 1, .95))
    return fig


def print_lens_report(run):
    m = run.metrics
    print('Общий Moser–Dijkstra: h =', run.config.cell_size, '; q =', run.config.interior_points_per_side)
    print('Статус:', m['comparison_status'])
    print(LENS_STATUS_MESSAGES[m['comparison_status']])
    print('OPL графа:', m['numerical_optical_path'])
    print('OPL найденной стационарной ветви:', m['continuous_optical_path'])
    print('Относительная ошибка OPL:', m['relative_optical_path_error'])
    print('Максимальный локальный / макроостаток Снеллиуса:', m['local_snell_max'], '/', m['macro_snell_max'])
    print('Контакты:', [v['point'] for v in m['transitions']])
    print('Близко к краю линзы / области:', m['near_rim'], '/', m['near_box'])
    print('Касаний / дополнительных касаний:', len(m['contacts']), '/', len(m['extra_boundary_contacts']))
    print('Узлов / рёбер:', m['graph_nodes'], '/', m['graph_edges'])


def run_lens_demo(config=LensConfig(), output_directory='lens_moser_results'):
    run = run_lens(config)
    folder = Path(output_directory)
    folder.mkdir(parents=True, exist_ok=True)
    record = lens_record(run)
    (folder/'current.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print_lens_report(run)
    fig = plot_saved_lens(record)
    fig.savefig(folder/'current.png', dpi=160)
    plt.show()
    plt.close(fig)
    return run


def run_lens_experiments(output_directory='lens_moser_results'):
    folder = Path(output_directory)
    folder.mkdir(parents=True, exist_ok=True)
    cases = [(name, LensConfig(curvature=a, cell_size=h, interior_points_per_side=q))
             for name, a in [('regular', .02), ('edge_case', .25)]
             for h in (1., .5, .25) for q in (1, 3, 7)]
    cases.append(('air_boundary_control', LensConfig(index_inside=3., mode='free')))
    records, rows = [], []
    columns = ['case', 'h', 'q', 'curvature', 'mode', 'constraint_policy', 'route_class', 'comparison_status',
               'numerical_optical_path', 'continuous_optical_path', 'graph_reference_relative_gap',
               'relative_optical_path_error', 'local_snell_max', 'macro_snell_max',
               'maximum_contact_error', 'approximate_path_hausdorff', 'near_rim', 'near_box',
               'boundary_gliding_length', 'graph_nodes', 'graph_edges', 'reference_count', 'reference_type',
               'build_seconds', 'solve_seconds', 'reference_seconds']
    for i, (name, c) in enumerate(cases, 1):
        run = run_lens(c)
        record = lens_record(run, name)
        records.append(record)
        row = dict(case=name, h=c.cell_size, q=c.interior_points_per_side, curvature=c.curvature, mode=c.mode)
        row.update({k: run.metrics[k] for k in columns if k not in row})
        rows.append(row)
        print(f'{i}/{len(cases)} {name}: h={c.cell_size:g}, q={c.interior_points_per_side}, '
              f'OPL={run.metrics["numerical_optical_path"]:.9f}, {run.metrics["comparison_status"]}', flush=True)
    with (folder/'lens_experiments.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (folder/'lens_runs.json').write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for name in ('regular', 'edge_case', 'air_boundary_control'):
        record = next(r for r in records if r['case'] == name and r['config']['cell_size'] == 1 and
                      r['config']['interior_points_per_side'] == 7)
        fig = plot_saved_lens(record)
        fig.savefig(folder/f'{name}.png', dpi=160)
        plt.close(fig)
    fig = plot_lens_experiments(folder/'lens_experiments.csv')
    fig.savefig(folder/'lens_resolution_study.png', dpi=170)
    plt.close(fig)
    return records


def plot_lens_experiments(csv_path):
    with Path(csv_path).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, case in enumerate(('regular', 'edge_case')):
        for q, color in ((1, '#82759d'), (3, '#279089'), (7, '#d6812c')):
            subset = sorted([r for r in rows if r['case'] == case and int(r['q']) == q], key=lambda r: float(r['h']), reverse=True)
            hh = [float(r['h']) for r in subset]
            axes[j, 0].plot(hh, [100*float(r['graph_reference_relative_gap']) for r in subset], 'o-', color=color, label=f'q={q}')
            axes[j, 1].plot(hh, [float(r['local_snell_max']) for r in subset], 'o-', color=color, label=f'q={q}')
        axes[j, 0].set_title(case+' — signed OPL gap to found branch')
        axes[j, 0].set_ylabel('100 × (graph − reference) / reference, %')
        axes[j, 0].axhline(0, color='gray', lw=.8)
        axes[j, 1].set_title(case+' — maximum local Snell residual')
        axes[j, 1].set_ylabel('Dimensionless')
        for ax in axes[j]:
            ax.grid(alpha=.25)
            ax.legend()
            ax.set_xticks([1., .5, .25])
    axes[0, 0].set_xlim(1.04, .21)
    for ax in axes[1]: ax.set_xlabel('h decreases → (q fixed on each curve)')
    fig.tight_layout()
    return fig
