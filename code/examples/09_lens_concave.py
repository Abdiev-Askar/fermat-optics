from pathlib import Path
import sys

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fermat_optics.api import run_example
from fermat_optics.problems.lens_transmission import LensConfig


CONFIG = LensConfig(
    source=(-1.0, -5.0),
    target=(1.0, 8.0),
    curvature=0.02,
    half_thickness=3.0,
    semi_aperture=3.0,
    kind='biconcave',
    index_outside=1.0,
    index_inside=1.5,
    cell_size=1.0,
    interior_points_per_side=7,
    margin=0.9,
    mode='through',
    reference_seeds=13,
)
SHOW_PLOTS = True
SAVE_TO = None


def main():
    return run_example('lens_concave', CONFIG, show=SHOW_PLOTS, output_directory=SAVE_TO)


if __name__ == "__main__":
    result = main()
