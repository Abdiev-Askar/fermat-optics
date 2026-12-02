from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "data" / (name + ".json")).read_text())


def refractive_index(point, record):
    x, y = point
    c, case = record["config"], record["case"]
    if case == "mirror":
        return c["refractive_index"]
    if case == "flat":
        return c["index_above"] if y > c["interface_y"] else c["index_below"]
    if case == "tilted":
        angle = math.radians(c["interface_angle_deg"])
        ox, oy = c["interface_point"]
        side = -(x - ox) * math.sin(angle) + (y - oy) * math.cos(angle)
        return c["index_positive"] if side > 0 else c["index_negative"]
    if case == "parabola":
        vx, vy = c["vertex"]
        return c["index_above"] if y > vy + c["coefficient"] * (x-vx)**2 else c["index_below"]
    if case == "circle":
        inside = math.dist(point, c["circle_center"]) < c["circle_radius"]
    elif case == "prism":
        v = np.asarray(c["vertices"])
        edges, offset = np.roll(v, -1, axis=0)-v, point-v
        cross = edges[:, 0]*offset[:, 1] - edges[:, 1]*offset[:, 0]
        inside = np.all(cross <= 0) or np.all(cross >= 0)
    else:
        sign = 1 if c["kind"] == "biconvex" else -1
        lo = -c["half_thickness"] + sign*c["curvature"]*x*x
        inside = abs(x) <= c["semi_aperture"] and lo < y < -lo
    return c["index_inside"] if inside else c["index_outside"]


def reference_path(record):
    if record.get("stationary_rays"):
        return record["stationary_rays"][0]["path"]
    m = record["metrics"]
    contact = m.get("analytic_contact", m.get("continuous_contact"))
    return [record["endpoints"][0], contact, record["endpoints"][1]]


def directed_sample_distance(path, other, intervals):
    p, other = np.asarray(path), np.asarray(other)
    t = np.linspace(0, 1, intervals+1)
    samples = (p[:-1, None, :] + t[None, :, None]*np.diff(p, axis=0)[:, None, :]).reshape(-1, 2)
    segments = np.diff(other, axis=0)
    length2 = np.sum(segments*segments, axis=1)
    result = 0.
    for start in range(0, len(samples), 2000):
        delta = samples[start:start+2000, None, :] - other[None, :-1, :]
        projection = np.clip(np.sum(delta*segments, axis=2)/length2, 0, 1)
        distances = np.linalg.norm(delta - projection[:, :, None]*segments, axis=2)
        result = max(result, float(np.min(distances, axis=1).max()))
    return result


def latex_number(cell):
    clean = cell.strip().replace("$", "").replace(r"^\circ", "")
    match = re.fullmatch(r"([\d.]+)\\times10\^\{(-?\d+)\}", clean)
    return float(match[1])*10**int(match[2]) if match else float(clean)


def main():
    manifest = read("manifest")
    for relative, expected in manifest["source_hashes"].items():
        assert hashlib.sha256((ROOT/"code"/relative).read_bytes()).hexdigest() == expected, relative

    groups = {
        "planar_metrics": [(f"figure_{case}_h1_q15", 1, 15) for case in ("mirror", "flat", "tilted")],
        "prism_metrics": [("prism", 1, 7), ("prism_lower_left", 1, 7)],
        "curved_metrics": [("circle", 1, 7), ("parabola", 1, 7)],
        "lens_metrics": [("lens_convex", 1, 7), ("lens_concave", 1, 7)],
    }
    results = []
    for table, specs in groups.items():
        lines = (ROOT/"tables"/(table+".tex")).read_text().strip().splitlines()
        assert len(lines) == len(specs)
        for line, (identifier, h, q) in zip(lines, specs):
            d = read(identifier)
            c, m = d["config"], d["metrics"]
            assert c["cell_size"] == h and c["interior_points_per_side"] == q
            path = np.asarray(d["path"])
            recovered = sum(float(np.linalg.norm(b-a))*refractive_index((a+b)/2, d)
                            for a, b in zip(path, path[1:]))
            assert math.isclose(recovered, m["numerical_optical_path"], abs_tol=1e-10)
            reference = m.get("analytic_optical_path", m.get("continuous_optical_path"))
            error_percent = 100*(recovered-reference)/reference
            contact = m.get("maximum_contact_error", m.get("contact_error"))
            if d["case"] == "mirror":
                local, macro = m["local_angle_residual_deg"], m["macro_angle_residual_deg"]
            else:
                local = m.get("local_snell_max", m.get("local_snell_residual_normalized"))
                macro = m.get("macro_snell_max", m.get("macro_snell_residual_normalized"))
            values = [error_percent, contact, m["approximate_path_hausdorff"], local, macro]
            displayed = [latex_number(cell) for cell in line.rstrip().removesuffix(r"\\").split("&")[1:]]
            for actual, printed in zip(values, displayed):
                assert math.isclose(actual, printed, rel_tol=5.1e-4, abs_tol=1e-10), (identifier, actual, printed)
            results.append(dict(record=identifier, h=h, q=q, recovered_opl=recovered,
                                cost_error_percent=error_percent, table_verified=True))

    dense_checks = []
    for identifier in manifest["baseline"]:
        if identifier == "sphere":
            continue
        d = read(identifier)
        path, reference = d["path"], reference_path(d)
        dense = max(directed_sample_distance(path, reference, 1000),
                    directed_sample_distance(reference, path, 1000))
        stored = d["metrics"]["approximate_path_hausdorff"]
        assert abs(dense-stored) < 1e-10, identifier
        dense_checks.append(dict(record=identifier, stored=stored, intervals_1000=dense))

    assert len(read("prism")["graph_candidates"]) == len(read("prism_lower_left")["graph_candidates"]) == 1
    vertex_record = read("prism_vertex")
    vertex = vertex_record["config"]["vertices"][0]
    contacts = [t["point"] for t in vertex_record["metrics"]["transitions"]]
    assert all(math.dist(contact, vertex) > 1e-3 for contact in contacts)

    output = dict(solver_core_hashes_verified=True, figure_table_records=results,
                  baseline_hausdorff_checks=dense_checks,
                  prism_single_pair_and_near_vertex_interpretations_verified=True)
    (ROOT/"validation"/"paper_data_checks_20261019.json").write_text(json.dumps(output, indent=2)+"\n")
    print(f"Verified {len(results)} illustrated configurations and {len(dense_checks)} Hausdorff baselines.")


if __name__ == "__main__":
    main()
