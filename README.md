# Geometrical Optics on a Moser Lattice
## A Benchmark Study of Accuracy and Stationarity

Askar Abdiev · Emir Anaraly Uulu

[Paper (PDF)](manuscript.pdf) · [Abstract (PDF)](abstract.pdf) · [Abstract (text)](abstract.txt) · [Reproduction instructions](REPRODUCE.txt)

We compare shortest graph paths with stationary rays for a mirror, straight and curved refracting interfaces, a prism, and two finite lens sections. The examples share a Moser graph construction and Dijkstra solver, with independent continuous reference calculations.

Across eight benchmark configurations at **h = 1, q = 7**, relative optical-length discrepancies ranged from **0.0643% to 0.1307%**. A separate circular transmission test illustrates the distinction between minimizing length and satisfying the refraction law: the reference search found three stationary rays, while the shortest graph path exited tangentially and violated Snell’s law at both contacts.

![Plane reflection and straight-interface refraction](figures/planar.png)

*Examples from the paper: red paths are graph solutions; blue paths are independent continuous references. These planar illustrations use h = 1, q = 15.*

### What the study tests

- One shared numerical engine across planar, finite, and curved interfaces.
- The separate effects of cell size **h**, cell-side sampling **q**, and alignment with the lattice.
- Optical-length accuracy, contact geometry, and agreement with reflection or refraction conditions.
- The difference between a minimum-cost path and a stationary ray when the permitted contact range has a boundary.

The study is two-dimensional and uses piecewise homogeneous media. The lens examples are finite parabolic sections; the `sphere` example is a circular section with entry and exit contacts.

### Run one example

With Python 3.12, run these commands from this directory:

```sh
python -m pip install -r requirements-paper.txt
python code/run.py flat --h 1 --q 7 --no-show --output results/flat
```

Open `results/flat/flat.json` for the path, contact position and errors. Its optical length should be approximately **10.7888142021**. The PNGs in the same folder show the computed path and its comparison with the reference. Use `python code/run.py --list` for all nine examples.

For Jupyter or Anaconda, open any of the [standalone notebooks](jupyter_examples/) and choose **Run All**. The first cell contains the grid and optical parameters. Each matching `.py` file can instead be copied into a single Python cell. The example named `sphere` models a two-dimensional section of a sphere.

### Examples

| Example | System | Jupyter notebook |
| --- | --- | --- |
| `mirror` | Plane reflection | [01_mirror.ipynb](jupyter_examples/01_mirror.ipynb) |
| `flat` | Horizontal refracting interface | [02_flat.ipynb](jupyter_examples/02_flat.ipynb) |
| `tilted` | Inclined refracting interface | [03_tilted.ipynb](jupyter_examples/03_tilted.ipynb) |
| `prism` | Entry and exit through a triangular prism | [04_prism.ipynb](jupyter_examples/04_prism.ipynb) |
| `circle` | One contact with a circular interface | [05_circle.ipynb](jupyter_examples/05_circle.ipynb) |
| `sphere` | Entry and exit through a circular section | [06_sphere.ipynb](jupyter_examples/06_sphere.ipynb) |
| `parabola` | One parabolic refracting interface | [07_parabola.ipynb](jupyter_examples/07_parabola.ipynb) |
| `lens_convex` | Finite biconvex parabolic section | [08_lens_convex.ipynb](jupyter_examples/08_lens_convex.ipynb) |
| `lens_concave` | Finite biconcave parabolic section | [09_lens_concave.ipynb](jupyter_examples/09_lens_concave.ipynb) |

The notebooks embed the same numerical modules for standalone use. After editing the shared engine, regenerate them with `python tools/build_notebooks.py`.

### Repository contents

| Location | Contents |
| --- | --- |
| [code/fermat_optics/](code/fermat_optics/) | Shared graph, solver, interfaces and reference calculations |
| [code/tests/](code/tests/) | Numerical and geometry tests |
| [jupyter_examples/](jupyter_examples/) | Nine standalone notebooks and matching Python scripts |
| [manuscript.tex](manuscript.tex), [abstract.tex](abstract.tex), [abstract_body.tex](abstract_body.tex) | LaTeX sources for the paper and abstract |
| [data/runs.csv](data/runs.csv) | Parameters and metrics for each named run in the main experiment |
| [data/](data/) | Full paths, contact costs, parameter sweeps and boundary diagnostics |
| [figures/](figures/) and [tables/](tables/) | Figures and tables used in the paper |
| [REPRODUCE.txt](REPRODUCE.txt) | Commands, experiment counts, tolerances and metric definitions |

### Rebuild the paper

Run these commands from the repository root. A LaTeX installation is needed
for the last four commands.

```sh
python tools/check_paper.py
python make_figures.py
pdflatex manuscript.tex
pdflatex manuscript.tex
pdflatex abstract.tex
pdflatex abstract.tex
```

The paper and abstract share `abstract_body.tex`. The supplied figures and tables
also let you compile the LaTeX sources without rerunning the numerical experiments.
See [REPRODUCE.txt](REPRODUCE.txt) for the full experiment commands and tolerances.

### Run the tests

```sh
python -m pip install "pytest>=9,<10"
cd code
python -m pytest -q
```

The lattice construction follows T. Arunthong et al., “Numerical Solutions to the Variational Problems by Dijkstra’s Path-Finding Algorithm,” *Applied Sciences* 14, 10674 (2024), [doi:10.3390/app142210674](https://doi.org/10.3390/app142210674).
