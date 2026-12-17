# AGENTS.md — Workspace Rules for First-Year Black Hole Clustering Mini-Project

## Project Purpose & Audience
This repository provides a zero-setup Google Colab mini-project and instructor data-preparation toolkit for 2-3 first-year undergraduate physics students exploring gravitational, potential-well, and geodesic black hole clustering.

## Architectural & Dependency Guardrails
- **Student-Side Zero-Setup Rule:** Code imported by the student Colab notebook (`src/bh_clustering/`) must depend exclusively on standard pre-installed Google Colab scientific Python packages (`numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`). Never require `geomstats`, `rdkit`, `torch`, C++ compilers, or MATLAB in student-facing modules.
- **Instructor-Side Isolation:** Optional domain packages (`scanpy`, `anndata`, `astroquery`, `astropy`, `opytimizer`) are permitted solely inside `scripts/instructor_*.py` and must include deterministic offline dataset synthesis fallbacks when network access or optional packages are unavailable inside a sandbox.
- **Pluggable Physics Engines:** Maintain all four engines (`"newtonian"`, `"viscous"`, `"geodesic"`, `"hatamlou_bha"`) behind a unified scikit-learn-compatible `UnifiedBlackHoleClusterer` class (`fit`, `fit_predict`) so the instructor can switch the default student engine via a single configuration variable.

## Numerical & Data Integrity Rules
- **Gaia 64-Bit Source IDs:** Read, store, and cross-match Gaia DR3 `source_id` values as `int64` or `str`—never cast 19-digit Gaia identifiers to `float64`.
- **Scanpy Diffusion Map Indexing:** In `scanpy.tl.diffmap`, column `0` of `adata.obsm["X_diffmap"]` is the non-informative steady-state eigenvector. Export columns `1:4` (`X_diffmap[:, 1:4]`) as `dc1`, `dc2`, `dc3` after casting `adata.X = adata.X.astype("float64")`.
- **Singularity Safety:** Include softening `eps_soft > 0` in Newtonian inverse-square denominators and a `1e-6` density floor in conformal metric weights `rho ** (-gamma)`.

## Writing & Verification Standards
- Write clear, direct scientific prose in all markdown, docstrings, and notebook cells, avoiding abstract buzzwords or differential-geometry jargon in student-facing materials.
- Always run `pytest -v` and confirm zero failures before reporting completion; never weaken or delete test assertions to make a failing check pass.
