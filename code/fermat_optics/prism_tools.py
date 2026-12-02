from dataclasses import replace
from pathlib import Path
import json
import platform

import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from .prism_geometry import PrismBoundary
from .problems.prism_transmission import PrismTransmissionConfig, run_prism_transmission, prism_transmission_summary


PRISM_STATUS_MESSAGES = {
    'same_route_class_comparison': 'Найден стационарный эталон с теми же гранями. Сравнивайте OPL, контакты и остатки Снеллиуса.',
    'boundary_minimum': 'Непрерывный минимум выбранной пары граней ушёл к вершине. Красная линия — минимум графа, не подтверждённый преломлённый луч.',
    'no_distinct_visible_face_pair': 'Нет двух разных строго видимых граней. Обычный путь A–P–Q–B с двумя преломлениями здесь недоступен; вершины и скользящие случаи исключены.',
    'no_graph_path': 'Граф не нашёл путь через допустимые грани. Проверьте h, q и геометрию; это не доказательство отсутствия физического луча.',
    'stationary_reference_not_found': 'Независимый поиск не подтвердил стационарный луч. Отсутствие всех лучей не доказано.',
    'selected_faces_differ_from_reference': 'Минимум графа и лучший найденный стационарный эталон выбрали разные пары граней.',
    'below_stationary_reference': 'Граф дешевле найденного стационарного эталона: проверьте граничный режим и численную проверку.',
    'contact_requires_detour': 'Контакты графа требуют обхода вместо прямых однородных ветвей.',
    'reference_disabled': 'Независимая проверка отключена. Путь графа рассчитан самостоятельно.',
    'computational_boundary_near': 'Путь близок к краю расчётной области: увеличьте margin для проверки.',
}


def prism_record(run, case='current'):
    record = prism_transmission_summary(run)
    record['case'] = case
    record['versions'] = dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    return record


def plot_saved_prism(record_or_path, show_candidates=False):
    record = json.loads(Path(record_or_path).read_text(encoding='utf-8')) if isinstance(record_or_path, (str, Path)) else record_or_path
    c, m, d = record['config'], record['metrics'], record['domain']
    prism = PrismBoundary(tuple(tuple(p) for p in c['vertices']))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor('#e6f1f8')
    ax.add_patch(Polygon(prism.vertices, closed=True, facecolor='#f4e1c8', edgecolor='#52565d', lw=1.6))
    if show_candidates:
        alternatives = [candidate for candidate in record['graph_candidates']
                        if tuple(candidate['faces']) != tuple(m['selected_faces'] or ())]
        for k, candidate in enumerate(alternatives):
            path = np.asarray(candidate['path'])
            ax.plot(path[:, 0], path[:, 1], color='#8c8790', lw=1, alpha=.5,
                    label='Other graph face pairs' if k == 0 else None)
    path = np.asarray(record['path'])
    if len(path):
        ax.plot(path[:, 0], path[:, 1], '.-', color='#c92c41', lw=1.8, ms=3.5, label='Moser–Dijkstra minimum', zorder=3)
    for i, ray in enumerate(record['stationary_rays']):
        points = np.asarray(ray['path'])
        ax.plot(points[:, 0], points[:, 1], '--', color='#187bb3', lw=2.1,
                alpha=1 if i == 0 else .55, label='Independent stationary ray' if i == 0 else None, zorder=4)
    for i, face in enumerate(prism.faces):
        p, normal = face.point_at(.5), prism.normals[i]
        ax.text(p[0]-.3*normal[0], p[1]-.3*normal[1], f'Face {i+1}', ha='center', va='center', fontsize=10,
                bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=2))
    for label, event in zip(('P', 'Q'), m['transitions']):
        p, normal = event['point'], prism.normals[event['face']]
        ax.plot([p[0]-.3*normal[0], p[0]+.3*normal[0]], [p[1]-.3*normal[1], p[1]+.3*normal[1]], ':', color='#555555')
        ax.plot(*p, 'o', color='#c92c41', ms=6, zorder=5)
        ax.annotate(label, p, xytext=(-16, 9) if label == 'P' else (8, -17), textcoords='offset points')
    for label, p in (('A', c['source']), ('B', c['target'])):
        ax.plot(*p, 'ko', ms=6, zorder=6)
        ax.annotate(label, p, xytext=(7, 7), textcoords='offset points', fontweight='bold')
    selection = m['selected_faces']
    faces = f'{selection[0]+1} → {selection[1]+1}' if selection else 'none'
    ax.set(xlim=(d['xmin'], d['xmax']), ylim=(d['ymin'], d['ymax']), xlabel='x', ylabel='y',
        title=f"Prism | h={c['cell_size']:g}, q={c['interior_points_per_side']} | faces: {faces}\n{m['comparison_status']}")
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.2)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    return fig


def print_prism_report(run):
    m = run.metrics
    readable = lambda faces: tuple(i+1 for i in faces) if faces is not None else None
    print(f'Общий Moser–Dijkstra: h={run.config.cell_size:g}, q={run.config.interior_points_per_side}')
    print('Видимые грани входа / выхода:', readable(m['entry_faces']), '/', readable(m['exit_faces']))
    print('Выбранные грани входа → выхода:', readable(m['selected_faces']))
    print('Статус:', m['comparison_status'])
    print(PRISM_STATUS_MESSAGES[m['comparison_status']])
    print('OPL графа / стационарного эталона:', m['numerical_optical_path'], '/', m['continuous_optical_path'])
    print('Относительная ошибка OPL:', m['relative_optical_path_error'])
    print('Максимальная ошибка контакта:', m['maximum_contact_error'])
    print('Локальный / макроостаток Снеллиуса:', m['local_snell_max'], '/', m['macro_snell_max'])
    print('Контактов:', m['contact_count'], '| стационарных эталонов:', m['stationary_ray_count'])
    if m['near_vertex']:
        print('Контакт близок к вершине: проверьте устойчивость при изменении h и q.')
    for candidate in m['pair_checks']:
        print('Пара граней', readable(candidate['faces']), ':', candidate['status'], '| OPL:', candidate.get('opl'))


def run_prism_demo(config=PrismTransmissionConfig(), output_directory='prism_results', show_candidates=False):
    run = run_prism_transmission(config)
    record = prism_record(run)
    folder = Path(output_directory)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'current.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print_prism_report(run)
    fig = plot_saved_prism(record, show_candidates)
    fig.savefig(folder/'current.png', dpi=160)
    plt.show()
    plt.close(fig)
    return run


def run_prism_examples(output_directory='prism_results'):
    base = PrismTransmissionConfig()
    cases = [('regular', base), ('old_left_right', replace(base, source=(-5., 1.), target=(5., .3))),
        ('lower_left_target', replace(base, source=(3., 5.), target=(-3., -4.))),
        ('vertex_minimum', replace(base, source=(-5., 1.), target=(0., -3.))),
        ('same_side', replace(base, source=(-5., 1.), target=(-5., 2.))),
        ('multiple_face_pairs', replace(base, source=(-3., 6.), target=(3., -2.)))]
    folder = Path(output_directory)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name, config in cases:
        run = run_prism_transmission(config)
        record = prism_record(run, name)
        records.append(record)
        print(name, '|', run.metrics['selected_faces'], '|', run.metrics['comparison_status'], flush=True)
        fig = plot_saved_prism(record, show_candidates=True)
        fig.savefig(folder/f'prism_{name}.png', dpi=150)
        plt.close(fig)
    (folder/'prism_runs.json').write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return records
