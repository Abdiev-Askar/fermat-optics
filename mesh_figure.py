from pathlib import Path
from io import BytesIO
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
BLUE = '#246da5'
RED = '#c12c42'
ORANGE = '#b16c20'
BOUNDARY = '#46545f'
EDGE = '#91a3b0'
AIR = '#eaf2f8'
TAN = '#f7ead9'

plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'font.size': 11,
    'mathtext.fontset': 'stix', 'axes.labelsize': 12,
    'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
    'axes.linewidth': .7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
    'axes.spines.top': True, 'axes.spines.right': True,
    'figure.facecolor': 'white', 'savefig.dpi': 230,
})


def curve(x):
    return (np.asarray(x) - .5)**2 + .18


def side_extrema(a, b):

    a, b = np.asarray(a), np.asarray(b)
    dx, dy = b - a
    coeff = np.array([-dx*dx, dy - 2*(a[0]-.5)*dx,
                      a[1] - curve(a[0])])
    ts = [0., 1.]
    if coeff[0] != 0:
        t = -coeff[1]/(2*coeff[0])
        if 0 < t < 1:
            ts.append(t)
    values = np.polyval(coeff, ts)
    return float(values.min()), float(values.max())


def base(ax):
    x = np.linspace(0, 1, 801)
    ax.set_facecolor(AIR)
    ax.fill_between(x, 0, curve(x), color=TAN, zorder=0)
    ax.plot(x, curve(x), color=BOUNDARY, lw=2.0, zorder=4)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal',
           xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel='$x$', ylabel='$y$')
    ax.set_xticklabels(['0', '0.5', '1'])
    ax.set_yticklabels(['0', '0.5', '1'])
    for spine in ax.spines.values():
        spine.set_color('#75828b')
        spine.set_linewidth(.85)
    ax.tick_params(length=3.5, width=.75, pad=5)
    ax.text(.07, .88, '$n_1$', color=BOUNDARY, fontsize=12, zorder=6,
            bbox=dict(facecolor=AIR, edgecolor='none', alpha=.94, pad=1.5))
    ax.text(.07, .065, '$n_2$', color=BOUNDARY, fontsize=12, zorder=6,
            bbox=dict(facecolor=TAN, edgecolor='none', alpha=.94, pad=1.5))


def dots(ax, points, color, size):
    points = np.asarray(points)
    ax.scatter(*points.T, s=size, facecolor=color, edgecolor='white',
               linewidth=.65, zorder=7, clip_on=False)


def main():
    q = 3
    ticks = np.linspace(0, 1, q+2)
    grid = np.unique(np.array(
        [(x, y) for x in ticks for y in (0., 1.)]
        + [(x, y) for y in ticks for x in (0., 1.)]), axis=0)
    interface = np.column_stack((ticks, curve(ticks)))
    import sys
    sys.path.insert(0, str(ROOT / 'code'))
    from fermat_optics.geometry import Rectangle
    from fermat_optics.lattice import MoserLatticeSpec, build_moser_mesh
    from fermat_optics.weights import RegionInterfaceOpticalWeight
    from fermat_optics.parabola_geometry import ParabolicInterface
    boundary = ParabolicInterface(1., (.5, .18))
    mesh = build_moser_mesh(MoserLatticeSpec(Rectangle(0, 1, 0, 1), 1, q),
        RegionInterfaceOpticalWeight(1., 1.5, boundary), conforming_interface=boundary)
    graph = dict(source='Shared Moser constructor, version 0.13.2', h=1, q=q,
        points=mesh.graph.points,
        interface_nodes=[i for i, p in enumerate(mesh.graph.points)
                         if abs(boundary.signed_distance(p)) < 1e-9],
        edges=[(i, e.target) for i, row in enumerate(mesh.graph.adjacency)
               for e in row if i < e.target])
    (ROOT / 'data' / 'mesh_cell_graph.json').write_text(json.dumps(graph, indent=2)+'\n')
    assert graph['h'] == 1 and graph['q'] == q
    points = np.asarray(graph['points'], dtype=float)
    edges = np.asarray(graph['edges'], dtype=int)
    surface_ids = set(graph['interface_nodes'])
    active_edges = np.array([(a, b) for a, b in edges
                             if not (a in surface_ids and b in surface_ids)], dtype=int)
    all_valid = points[active_edges]
    expected_points = np.vstack([grid, interface])
    assert len(points) == len(expected_points)
    assert all(np.min(np.linalg.norm(points-point, axis=1)) < 1e-10
               for point in expected_points)
    assert len({tuple(edge) for edge in edges}) == len(edges)
    for a, b in all_valid:
        lo, hi = side_extrema(a, b)
        assert lo >= -1e-12 or hi <= 1e-12
    selected = int(np.argmin(np.linalg.norm(points-[0., .25], axis=1)))
    p = points[selected]
    assert np.allclose(p, [0., .25]) and selected not in surface_ids
    kept_ids = sorted({int(b if a == selected else a) for a, b in active_edges
                       if a == selected or b == selected})
    rejected_ids = [j for j in range(len(points)) if j != selected and j not in kept_ids]
    valid = [(p, points[j]) for j in kept_ids]
    rejected = [(p, points[j]) for j in rejected_ids]
    assert len(kept_ids)+len(rejected_ids) == len(points)-1
    assert len(grid) == 4*(q+1)
    assert np.allclose(interface[:, 1], curve(interface[:, 0]))
    for a, b in valid:
        lo, hi = side_extrema(a, b)
        assert hi <= 1e-12
    for a, b in rejected:
        lo, hi = side_extrema(a, b)
        assert hi > 1e-12

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.0))
    fig.subplots_adjust(left=.065, right=.985, top=.865, bottom=.245, wspace=.16)
    for ax in axes:
        base(ax)
    axes[0].set_title('(a) One-contact graph', fontsize=13, pad=12)
    axes[0].add_collection(LineCollection(all_valid, colors='#738b9d',
                                         linewidths=.55, alpha=.36, zorder=2))
    dots(axes[0], grid, BLUE, 29)
    dots(axes[0], interface, RED, 42)
    axes[0].text(.96, .94, r'$h=1,\ q=3$', ha='right', va='top',
                 transform=axes[0].transAxes, fontsize=11.5, zorder=6,
                 bbox=dict(facecolor=AIR, edgecolor='none', alpha=.95, pad=2.))

    ax = axes[1]
    ax.set_title('(b) Candidate chords from $i$', fontsize=13, pad=12)
    ax.add_collection(LineCollection(rejected, colors=ORANGE, linewidths=1.05,
                                     alpha=.64, linestyles=(0, (4, 3)), zorder=2))
    ax.add_collection(LineCollection(valid, colors='#667e8e', linewidths=1.35,
                                     alpha=.95, zorder=3))
    dots(ax, grid, BLUE, 29)
    dots(ax, interface, RED, 42)
    ax.scatter(*p, s=110, facecolor='none', edgecolor='#17232c',
               linewidth=1.45, zorder=9, clip_on=False)
    ax.annotate('$i$', p, xytext=(-13, 0), textcoords='offset points',
                ha='right', va='center', fontsize=14, color='#17232c')

    handles = [
        Line2D([], [], marker='o', ls='', color=BLUE, ms=5, label='Grid node'),
        Line2D([], [], marker='o', ls='', color=RED, ms=6, label='Interface node'),
        Line2D([], [], marker='o', ls='', color='#17232c', markerfacecolor='none',
               ms=7, markeredgewidth=1.3, label='Selected node $i$'),
        Line2D([], [], color='#667e8e', lw=1.3, label='Kept chord'),
        Line2D([], [], color=ORANGE, lw=1.3, ls='--', label='Rejected candidate'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .015),
               ncol=5, frameon=False, fontsize=11.5, columnspacing=.8,
               handlelength=1.2, handletextpad=.5)

    for extension in ('pdf', 'png'):
        buffer = BytesIO()
        fig.savefig(buffer, format=extension)
        (OUT/f'mesh.{extension}').write_bytes(buffer.getvalue())
    plt.close(fig)
    result = {'cell_size': 1, 'q': q, 'grid_nodes': len(grid),
              'all_graph_nodes': len(points), 'geometrically_admissible_edges': len(edges),
              'shown_one_contact_edges': len(active_edges),
              'omitted_absorbing_to_absorbing_edges': len(edges)-len(active_edges),
              'graph_source': graph['source'],
              'interface_nodes': interface.tolist(), 'selected_node': selected,
              'selected_point': p.tolist(), 'candidate_connections': len(points)-1,
              'kept_neighbor_ids': kept_ids, 'rejected_neighbor_ids': rejected_ids,
              'kept_connections': len(valid), 'rejected_connections': len(rejected),
              'geometry_assertions': 'passed'}
    (ROOT/'validation'/'mesh_figure_checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Saved mesh.pdf and mesh.png; exact geometry checks passed.')


if __name__ == '__main__':
    main()
