"""Headless plotting tests, notebook schema/syntax checks, and jargon guardrails."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.cluster import KMeans

from bh_clustering import (
    UnifiedBlackHoleClusterer,
    plot_hematopoiesis_3d_and_markers,
    plot_phase_diagram_heatmap,
    plot_pleiades_kinematics_and_hr,
    plot_potential_and_trajectories_2d,
    plot_voronoi_vs_geodesic_comparison,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def test_all_five_plotting_helpers_return_figures() -> None:
    df_moons = pd.read_csv(DATA_DIR / "synthetic_moons.csv")
    X_m = df_moons[["x1", "x2"]].to_numpy()
    geo = UnifiedBlackHoleClusterer(engine="geodesic", n_sinks=2)
    geo.fit(X_m)
    km_labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X_m)

    fig1 = plot_potential_and_trajectories_2d(X_m, geo)
    assert isinstance(fig1, Figure)
    plt.close(fig1)

    fig2 = plot_voronoi_vs_geodesic_comparison(X_m, km_labels, geo)
    assert isinstance(fig2, Figure)
    plt.close(fig2)

    sigmas = np.array([0.2, 0.4, 0.6])
    r_ehs = np.array([0.3, 0.6])
    ari_grid = np.array([[0.8, 0.9, 0.7], [0.7, 0.85, 0.65]])
    nc_grid = np.array([[3, 2, 2], [2, 2, 1]])
    fig3 = plot_phase_diagram_heatmap(sigmas, r_ehs, ari_grid, nc_grid, sigma_crit=0.45)
    assert isinstance(fig3, Figure)
    plt.close(fig3)

    df_p = pd.read_csv(DATA_DIR / "gaia_pleiades_kinematics.csv", dtype={"source_id": np.int64})
    visc_p = UnifiedBlackHoleClusterer(engine="viscous", single_core_capture=True)
    pred_p = visc_p.fit_predict(df_p[["pmra_scaled", "pmdec_scaled", "plx_scaled"]].to_numpy())
    fig4 = plot_pleiades_kinematics_and_hr(df_p, pred_p)
    assert isinstance(fig4, Figure)
    plt.close(fig4)

    df_h = pd.read_csv(DATA_DIR / "hematopoiesis_paul15_3d.csv")
    geo_h = UnifiedBlackHoleClusterer(engine="geodesic", n_sinks=4)
    pred_h = geo_h.fit_predict(df_h[["dc1", "dc2", "dc3"]].to_numpy())
    fig5 = plot_hematopoiesis_3d_and_markers(df_h, pred_h)
    assert isinstance(fig5, Figure)
    plt.close(fig5)


def test_notebook_valid_json_syntax_and_config() -> None:
    nb_path = REPO_ROOT / "notebooks" / "FirstYear_BlackHole_Clustering_Lab.ipynb"
    assert nb_path.exists()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb_data["nbformat"] == 4
    assert len(nb_data["cells"]) >= 8

    code_cells = [c for c in nb_data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    all_code = "\n".join("".join(c["source"]) for c in code_cells)
    assert 'DEFAULT_ENGINE = "geodesic"' in all_code

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"notebook_cell_{idx}")

    try:
        import nbformat

        nb_obj = nbformat.reads(nb_path.read_text(encoding="utf-8"), as_version=4)
        nbformat.validate(nb_obj)
    except ImportError:
        pass


def test_student_materials_avoid_advanced_jargon() -> None:
    banned_terms = ["christoffel", "riemannian connection", "persistent homology"]
    targets = [
        REPO_ROOT / "notebooks" / "FirstYear_BlackHole_Clustering_Lab.ipynb",
        REPO_ROOT / "docs" / "FirstYear_MiniProject_Handout.md",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower()
        for term in banned_terms:
            assert term not in text, f"Banned jargon {term!r} found in {path}"
