import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle as CirclePatch

from .problems.sphere_transmission import (
    SPHERE_STATUS_MESSAGES, run_sphere_transmission, sphere_summary,
)
from .sphere_reference import sphere_stationarity


def _visible_circle_arc(config, endpoint):
    dx, dy = endpoint[0]-config.center[0], endpoint[1]-config.center[1]
    return math.atan2(dy, dx), math.acos(config.radius/math.hypot(dx, dy))


def _relative_circle_angle(config, point, origin):
    angle = config.interface.angle_of(point)-origin
    return math.atan2(math.sin(angle), math.cos(angle))


def _golden_profile_minimum(function, left, right):
    ratio = (math.sqrt(5.)-1.)/2.
    x1, x2 = right-ratio*(right-left), left+ratio*(right-left)
    f1, f2 = function(x1), function(x2)
    for _ in range(64):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right-ratio*(right-left)
            f1 = function(x1)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left+ratio*(right-left)
            f2 = function(x2)
    return min(((f1, x1), (f2, x2)))


def sphere_continuous_envelope(config, exit_relative_radians, entry_samples=1201):
    if int(entry_samples) != entry_samples or entry_samples < 65:
        raise ValueError('entry_samples must be an integer >= 65.')
    alpha_a, beta_a = _visible_circle_arc(config, config.source)
    alpha_b, beta_b = _visible_circle_arc(config, config.target)
    exit_angles = np.asarray(exit_relative_radians, dtype=float)
    if not np.isfinite(exit_angles).all() or np.any(np.abs(exit_angles) > beta_b+1e-9):
        raise ValueError('Exit angles must lie on the arc visible from B.')
    relative = np.linspace(-beta_a, beta_a, int(entry_samples))
    absolute = alpha_a+relative
    center = np.asarray(config.center)
    entries = center+config.radius*np.column_stack((np.cos(absolute), np.sin(absolute)))
    first_cost = config.index_outside*np.linalg.norm(entries-np.asarray(config.source), axis=1)
    values, minimizing_entries, degenerate_limits = [], [], []
    for angle in exit_angles:
        q = config.interface.point_at(alpha_b+float(angle))
        last_cost = config.index_outside*math.dist(q, config.target)
        costs = first_cost+config.index_inside*np.linalg.norm(entries-np.asarray(q), axis=1)+last_cost

        def objective(phi):
            p = config.interface.point_at(alpha_a+phi)
            return (config.index_outside*math.dist(config.source, p)
                    + config.index_inside*math.dist(p, q)+last_cost)

        sampled_best = int(np.argmin(costs))
        candidates = [(float(costs[sampled_best]), float(relative[sampled_best])),
                      (float(costs[0]), -beta_a), (float(costs[-1]), beta_a)]
        minima = np.flatnonzero((costs[1:-1] <= costs[:-2]) & (costs[1:-1] <= costs[2:])
                               & ((costs[1:-1] < costs[:-2]) | (costs[1:-1] < costs[2:])))+1
        for i in minima:
            candidates.append(_golden_profile_minimum(objective, float(relative[i-1]), float(relative[i+1])))
        coincident = _relative_circle_angle(config, q, alpha_a)
        if abs(coincident) <= beta_a+1e-13:
            coincident = min(beta_a, max(-beta_a, coincident))
            candidates.append((objective(coincident), coincident))
        value, phi = min(candidates)
        values.append(value)
        minimizing_entries.append(math.degrees(phi))
        degenerate_limits.append(math.dist(config.interface.point_at(alpha_a+phi), q) <= 1e-8*config.radius)
    return {'opl': values, 'entry_relative_deg': minimizing_entries,
            'degenerate_limit': degenerate_limits}


def sphere_diagnostic_record(run, profile_points=601, entry_samples=1201):
    if int(profile_points) != profile_points or profile_points < 65:
        raise ValueError('profile_points must be an integer >= 65.')
    cfg, sol = run.config, run.solution
    alpha_a, beta_a = _visible_circle_arc(cfg, cfg.source)
    alpha_b, beta_b = _visible_circle_arc(cfg, cfg.target)
    rows = []
    for sample in sol.second_surface_functional:
        p, q = run.graph.points[sample.first_surface_node], run.graph.points[sample.second_surface_node]
        straight = cfg.index_outside*(math.dist(cfg.source, p)+math.dist(q, cfg.target))+cfg.index_inside*math.dist(p, q)
        if sample.value < straight-1e-9*max(1., straight):
            raise ValueError('A graph cost is below the straight-leg lower bound at its own contacts.')
        rows.append({'entry_node': sample.first_surface_node, 'exit_node': sample.second_surface_node,
                     'entry_relative_deg': math.degrees(_relative_circle_angle(cfg, p, alpha_a)),
                     'exit_relative_deg': math.degrees(_relative_circle_angle(cfg, q, alpha_b)),
                     'graph_opl': sample.value, 'straight_opl_at_same_contacts': straight})
    rows.sort(key=lambda row: row['exit_relative_deg'])
    if not math.isclose(min(row['graph_opl'] for row in rows), sol.optical_path, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('The plotted minimum must equal the actual Dijkstra result.')
    graph_angles = np.radians([row['exit_relative_deg'] for row in rows])
    angles = np.unique(np.concatenate((np.linspace(-beta_b, beta_b, int(profile_points)), graph_angles)))
    envelope = sphere_continuous_envelope(cfg, angles, entry_samples)
    for row, angle in zip(rows, graph_angles):
        row['continuous_envelope_opl'] = envelope['opl'][int(np.searchsorted(angles, angle))]
    p, q = run.graph.points[sol.first_surface_node], run.graph.points[sol.second_surface_node]
    phi, psi = _relative_circle_angle(cfg, p, alpha_a), _relative_circle_angle(cfg, q, alpha_b)
    gradient = (sphere_stationarity(cfg.source, cfg.target, p, q, cfg.interface,
                cfg.index_outside, cfg.index_inside) if math.dist(p, q) > 1e-10*cfg.radius else None)
    stationary = []
    for i, ray in enumerate(run.references, 1):
        stationary.append({'number': i, 'entry': ray.entry, 'exit': ray.exit,
                           'entry_relative_deg': math.degrees(_relative_circle_angle(cfg, ray.entry, alpha_a)),
                           'exit_relative_deg': math.degrees(_relative_circle_angle(cfg, ray.exit, alpha_b)),
                           'opl': ray.optical_path, 'stationarity_residual': ray.stationarity_residual})
    record = sphere_summary(run)
    record.update(path=run.path_points, schema_version=1,
        diagnostic={
            'formula': 'F(psi)=inf_phi [n_out*|A-P(phi)| + n_in*|P(phi)-Q(psi)| + n_out*|Q(psi)-B|]',
            'method': 'independent entry scan, every sampled local minimum refined; arc endpoints included; no completeness proof',
            'profile_points': int(profile_points), 'entry_samples': int(entry_samples),
            'entry_visibility_limit_deg': math.degrees(beta_a), 'exit_visibility_limit_deg': math.degrees(beta_b),
            'chosen_entry_relative_deg': math.degrees(phi), 'chosen_exit_relative_deg': math.degrees(psi),
            'entry_visibility_margin_deg': math.degrees(max(0., beta_a-abs(phi))),
            'exit_visibility_margin_deg': math.degrees(max(0., beta_b-abs(psi))),
            'straight_contact_stationarity': gradient,
            'min_graph_minus_envelope': min(row['graph_opl']-row['continuous_envelope_opl'] for row in rows),
            'graph_samples': rows, 'stationary_markers': stationary,
            'continuous_profile': {'exit_relative_deg': np.degrees(angles).tolist(), **envelope},
        })
    return record


def plot_saved_sphere(record_or_path, show=True):
    data = (json.loads(Path(record_or_path).read_text(encoding='utf-8'))
            if isinstance(record_or_path, (str, Path)) else record_or_path)
    cfg, metrics, d = data['config'], data['metrics'], data['diagnostic']
    fig, (ax_ray, ax_cost) = plt.subplots(1, 2, figsize=(14.6, 7.2))
    fig.subplots_adjust(left=.06, right=.98, bottom=.23, top=.81, wspace=.25)
    fig.suptitle('Сфера: какой путь выбирает Дейкстра', fontsize=19, fontweight='bold', y=.97)
    fig.text(.5, .91, f"A={tuple(cfg['source'])}, B={tuple(cfg['target'])}; R={cfg['radius']:g}; "
             f"n снаружи={cfg['index_outside']:g}, n внутри={cfg['index_inside']:g}; "
             f"h={cfg['cell_size']:g}, q={cfg['interior_points_per_side']}", ha='center', fontsize=11)
    ax_ray.set_facecolor('#EDF5FB')
    ax_ray.add_patch(CirclePatch(cfg['center'], cfg['radius'], facecolor='#F7E6D4', edgecolor='#555555', lw=1.6))
    for ray in d['stationary_markers']:
        ax_ray.plot(*zip(cfg['source'], ray['entry'], ray['exit'], cfg['target']), '--',
                    color='#237DB5', lw=2, alpha=1 if ray['number'] == 1 else .5,
                    label='Стационарные лучи' if ray['number'] == 1 else None)
    ax_ray.plot(*zip(*data['path']), '-o', color='#D63432', lw=2.5, ms=2.8, zorder=4, label='Реальный путь графа')
    for label, point, offset in [('A', cfg['source'], (-13, 10)), ('B', cfg['target'], (7, -17)),
                               ('$P_h$', metrics['entry']['contact'], (-23, 11)),
                               ('$Q_h$', metrics['exit']['contact'], (7, 11))]:
        ax_ray.scatter(*point, color='#202B33', s=34, zorder=6)
        ax_ray.annotate(label, point, xytext=offset, textcoords='offset points', fontsize=12)
    bounds = data['domain']
    ax_ray.set(xlim=(bounds['xmin'], bounds['xmax']), ylim=(bounds['ymin'], bounds['ymax']),
               aspect='equal', xlabel='x', ylabel='y', title='Два контакта: вход P и выход Q')
    ax_ray.grid(alpha=.15)
    ax_ray.legend(loc='upper right', fontsize=9)
    profile = d['continuous_profile']
    ax_cost.plot(profile['exit_relative_deg'], profile['opl'], color='#237DB5', lw=2.3,
                 label=r'Непрерывный минимум $F(\psi)$', zorder=2)
    samples = d['graph_samples']
    ax_cost.scatter([s['exit_relative_deg'] for s in samples], [s['graph_opl'] for s in samples],
                    s=20, color='#D63432', edgecolors='white', linewidths=.35, zorder=4,
                    label=r'Значения Дейкстры $F_h(Q)$')
    ax_cost.scatter(d['chosen_exit_relative_deg'], metrics['numerical_optical_path'], marker='*', s=240,
                    color='#D63432', edgecolors='#66110E', linewidths=.6, zorder=7, label='Выбранный минимум графа')
    for ray in d['stationary_markers']:
        ax_cost.scatter(ray['exit_relative_deg'], ray['opl'], marker='X', s=90, color='#1B333E',
                        edgecolors='white', linewidths=.8, zorder=6,
                        label='Стационарные лучи' if ray['number'] == 1 else None)
        ax_cost.annotate(str(ray['number']), (ray['exit_relative_deg'], ray['opl']), xytext=(7, 7),
                         textcoords='offset points', fontsize=9)
    limit = d['exit_visibility_limit_deg']
    for sign in (-1, 1):
        ax_cost.axvline(sign*limit, ls='--', lw=1, color='#7C858B',
                        label='Касательные QB' if sign == -1 else None)
    ax_cost.set(xlim=(-limit*1.07, limit*1.07), xlabel=r'Положение выхода Q: $\psi$ (градусы)',
                ylabel='Оптическая длина', title='Что минимизируется при выборе выхода')
    ax_cost.ticklabel_format(axis='y', useOffset=False)
    ax_cost.grid(alpha=.17)
    ax_cost.legend(loc='best', fontsize=8.5)
    fig.text(.06, .145, r'$F(\psi)=\inf_{\varphi} L(\varphi,\psi)$: для каждого выхода выбирается лучший вход.', fontsize=12)
    fig.text(.06, .103, 'Красные точки — исходные стоимости графа. Крестики — стационарные лучи; они могут лежать выше синей кривой.', fontsize=10)
    fig.text(.06, .063, f"Выход от края видимости: {d['exit_visibility_margin_deg']:.5g}°. "
             f"Локальные остатки Снеллиуса: вход {metrics['entry']['local_snell_residual_normalized']:.4g}, "
             f"выход {metrics['exit']['local_snell_residual_normalized']:.4g}.", fontsize=10, color='#4D5960')
    fig.text(.06, .026, 'ψ — координата контакта относительно направления CB, не угол преломления. Синяя кривая рассчитана численно.', fontsize=9, color='#4D5960')
    if show:
        plt.show()
    return fig


def save_sphere_diagnostics(record, directory, figure):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'sphere_result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    rows = record['diagnostic']['graph_samples']
    with (directory/'sphere_functional.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure.savefig(directory/'sphere_diagnostics.png', dpi=180, facecolor='white')


def run_sphere_demo(config, directory='sphere_results', profile_points=601, entry_samples=1201, show=True):
    run = run_sphere_transmission(config)
    record = sphere_diagnostic_record(run, profile_points, entry_samples)
    fig = plot_saved_sphere(record, show=False)
    save_sphere_diagnostics(record, directory, fig)
    m, d = record['metrics'], record['diagnostic']
    print(SPHERE_STATUS_MESSAGES[m['comparison_status']])
    print('OPL графа:', m['numerical_optical_path'])
    print('OPL стационарных лучей:', [ray['opl'] for ray in d['stationary_markers']])
    print('До края видимости: вход / выход (градусы):', d['entry_visibility_margin_deg'], d['exit_visibility_margin_deg'])
    print('Локальные остатки Снеллиуса: вход / выход:', m['entry']['local_snell_residual_normalized'], m['exit']['local_snell_residual_normalized'])
    print('Производные L по контактам, нормированные:', d['straight_contact_stationarity'])
    if any(d['continuous_profile']['degenerate_limit']):
        print('Синяя кривая включает вырожденный предел P=Q; он не является обычным прохождением через сферу.')
    if d['min_graph_minus_envelope'] < -1e-8*max(1., m['numerical_optical_path']):
        print('Поиск непрерывного минимума требует уточнения: увеличь entry_samples.')
    print('Сохранены sphere_result.json, sphere_functional.csv и sphere_diagnostics.png в', directory)
    if show:
        plt.show()
    return run, record, fig
