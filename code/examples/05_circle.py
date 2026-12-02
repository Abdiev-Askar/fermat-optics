from pathlib import Path
import sys

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fermat_optics.api import run_example
from fermat_optics.problems.curved_refraction import CurvedRefractionConfig
from fermat_optics.geometry import Rectangle


CONFIG = CurvedRefractionConfig(
    source=(-5.0, 1.5),
    target=(0.9, -0.7),
    circle_center=(0.2, -0.1),
    circle_radius=2.35,
    domain=Rectangle(xmin=-6.0, xmax=6.0, ymin=-5.0, ymax=5.0),
    cell_size=1.0,
    interior_points_per_side=7,
    index_outside=1.0,
    index_inside=1.5,
)
SHOW_PLOTS = True
SAVE_TO = None


def main():
    return run_example('circle', CONFIG, show=SHOW_PLOTS, output_directory=SAVE_TO)


if __name__ == "__main__":
    result = main()
