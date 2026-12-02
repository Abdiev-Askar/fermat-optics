from pathlib import Path
import sys

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fermat_optics.api import run_example
from fermat_optics.problems.prism_transmission import PrismTransmissionConfig


CONFIG = PrismTransmissionConfig(
    source=(-4.0, 6.0),
    target=(2.0, -2.0),
    vertices=((-2.0, -0.4641016151377544), (0.0, 3.0), (2.0, -0.4641016151377544)),
    index_outside=1.0,
    index_inside=1.5,
    cell_size=1.0,
    interior_points_per_side=7,
    margin=1.0,
)
SHOW_PLOTS = True
SAVE_TO = None


def main():
    return run_example('prism', CONFIG, show=SHOW_PLOTS, output_directory=SAVE_TO)


if __name__ == "__main__":
    result = main()
