from pathlib import Path
import sys

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fermat_optics.api import run_example
from fermat_optics.problems.parabolic_refraction import ParabolicRefractionConfig
from fermat_optics.geometry import Rectangle


CONFIG = ParabolicRefractionConfig(
    source=(-3.0, 10.0),
    target=(3.0, -1.5),
    coefficient=1.0,
    vertex=(0.0, 0.0),
    index_above=1.0,
    index_below=1.5,
    domain=Rectangle(xmin=-4.0, xmax=4.0, ymin=-3.0, ymax=12.0),
    cell_size=1.0,
    interior_points_per_side=7,
    mode='single',
)
SHOW_PLOTS = True
SAVE_TO = None


def main():
    return run_example('parabola', CONFIG, show=SHOW_PLOTS, output_directory=SAVE_TO)


if __name__ == "__main__":
    result = main()
