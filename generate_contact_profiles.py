from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
from fermat_optics.api import make_config, run_case
from fermat_optics.geometry import Rectangle


def main():
    profiles = {}
    for name in ('mirror', 'flat', 'tilted', 'circle', 'circle_tangent'):
        saved = json.loads((ROOT / 'data' / f'{name}.json').read_text())
        parameters = dict(saved['config'])
        parameters['domain'] = Rectangle(**parameters['domain'])
        cfg = type(make_config(saved['case']))(**parameters)
        run = run_case(saved['case'], cfg)
        solution = run.solution
        points = run.mesh.graph.points
        samples = [dict(point=list(points[s.node_id]), value=s.value)
                   for s in solution.surface_functional if math.isfinite(s.value)]
        expected = saved['metrics']['numerical_optical_path']
        assert math.isclose(solution.optical_path, expected, rel_tol=0, abs_tol=1e-11)
        assert math.isclose(min(s['value'] for s in samples), expected, rel_tol=0, abs_tol=1e-11)
        assert len(run.path_points) == len(saved['path'])
        assert max(math.dist(p, q) for p, q in zip(run.path_points, saved['path'])) < 1e-11
        profiles[name] = dict(config=asdict(cfg), samples=samples,
            chosen_contact=list(points[solution.surface_node]),
            graph_cost=solution.optical_path,
            matches_saved_path=True, minimum_verified=True)
        print(name, len(samples), 'contact costs; saved path and minimum verified', flush=True)
    output = dict(description='Extra diagnostics for five existing configurations; no new physical cases.',
                  solver_version='0.13.2', profiles=profiles)
    (ROOT / 'data' / 'contact_profiles.json').write_text(
        json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
