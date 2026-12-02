from pathlib import Path
import sys

if "__file__" in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fermat_optics.api import run_example
from fermat_optics.problems.sphere_transmission import SphereTransmissionConfig


CONFIG = SphereTransmissionConfig(
    source=(-3.0, 1.0),
    target=(3.0, -2.0),
    center=(0.0, 0.0),
    radius=2.0,
    index_outside=1.0,
    index_inside=1.5,
    cell_size=0.5,
    interior_points_per_side=7,
    margin=1.0,
    reference_samples=4097,
)
SHOW_PLOTS = True
SAVE_TO = None


def main():
    return run_example('sphere', CONFIG, show=SHOW_PLOTS, output_directory=SAVE_TO)


if __name__ == "__main__":
    result = main()
