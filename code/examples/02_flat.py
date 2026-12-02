from pathlib import Path
import sys

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fermat_optics.api import run_example
from fermat_optics.problems.flat_refraction import FlatRefractionConfig
from fermat_optics.geometry import Rectangle


CONFIG = FlatRefractionConfig(
    source=(-3.0, 2.0),
    target=(4.0, -3.0),
    interface_y=0.0,
    domain=Rectangle(xmin=-6.0, xmax=7.0, ymin=-4.0, ymax=4.0),
    cell_size=1.0,
    interior_points_per_side=7,
    index_above=1.0,
    index_below=1.5,
)
SHOW_PLOTS = True
SAVE_TO = None


def main():
    return run_example('flat', CONFIG, show=SHOW_PLOTS, output_directory=SAVE_TO)


if __name__ == "__main__":
    result = main()
