# Numerical checks

These records accompany the supplied numerical results:

- `paper_data_checks_20261019.json`: source hashes, reconstructed optical lengths,
  figure-table comparisons and sampled Hausdorff baselines.
- `mesh_figure_checks.json`: nodes, chords and admissibility checks for Figure 1.
- `figure_regeneration_check.json`: figure and table reproduction checks.
- `source_and_record_consistency.json`: experiment counts and agreement between
  the shared modules and standalone examples.
- `notebook_execution_20261101.json`: independent notebook runs and parameter checks.
- `notebook_plot_reproduction.json`: agreement of notebook outputs and plot exports.

Run `python tools/check_paper.py` from the repository root to verify the supplied
figure-table records and baseline path distances. Run `python -m pytest -q` from the `code/` directory
for the solver tests. Instructions for rebuilding and independently executing all
nine notebooks are in `REPRODUCE.txt`.
