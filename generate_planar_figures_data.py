from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from fermat_optics.api import make_config, run_case, case_record
from generate_results import write_json


def main():
    profiles = {}
    for name in ('mirror', 'flat', 'tilted'):
        baseline = json.loads((ROOT / 'data' / f'{name}.json').read_text())
        cfg = make_config(name, h=1, q=15)
        expected_config = dict(baseline['config'], interior_points_per_side=15)
        assert json.loads(json.dumps(asdict(cfg))) == expected_config
        run = run_case(name, cfg)
        solution = run.solution
        points = run.mesh.graph.points
        samples = [dict(point=list(points[s.node_id]), value=s.value)
                   for s in solution.surface_functional if math.isfinite(s.value)]
        cost = solution.optical_path
        edge_sum = sum(next(e.weight for e in run.mesh.graph.adjacency[u]
                            if e.target == v)
                       for u, v in zip(solution.path, solution.path[1:]))
        assert math.isclose(min(s['value'] for s in samples), cost, abs_tol=1e-11, rel_tol=0)
        assert math.isclose(edge_sum, cost, abs_tol=1e-11, rel_tol=0)
        assert len(run.path_points) == len(solution.path)
        assert all(math.dist(p, points[i]) < 1e-11
                   for p, i in zip(run.path_points, solution.path))
        record = dict(case_record(name, run), id=f'figure_{name}_h1_q15',
                      endpoints=[list(cfg.source), list(cfg.target)], domain=asdict(cfg.domain))
        ref = record['metrics'].get('analytic_optical_path',
                                   record['metrics'].get('continuous_optical_path'))
        assert cost >= ref - 1e-11
        write_json(ROOT / 'data' / f'figure_{name}_h1_q15.json', record)
        profiles[name] = dict(config=asdict(cfg), samples=samples,
            chosen_contact=list(points[solution.surface_node]), graph_cost=cost,
            minimum_verified=True, recovered_path_cost_verified=True)
        print(f'{name}: q=15, OPL={cost:.12f}, contact={points[solution.surface_node]}, '
              f'error={100*(cost/ref-1):.6f}%; checks passed', flush=True)
    write_json(ROOT / 'data' / 'planar_figure_profiles.json', dict(
        description='Three planar illustrations at h=1, q=15.',
        solver_version='0.13.2', profiles=profiles))


if __name__ == '__main__':
    main()
