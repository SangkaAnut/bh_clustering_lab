"""Quantitative verification suite for UnifiedBlackHoleClusterer and baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

from bh_clustering import (
    UnifiedBlackHoleClusterer,
    compute_kde_potential,
    run_baselines,
    run_opytimizer_bh,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_curved_moons_geodesic_beats_linear_cuts() -> None:
    df = pd.read_csv(DATA_DIR / "synthetic_moons.csv")
    X = df[["x1", "x2"]].to_numpy()
    y = df["true_label"].to_numpy()

    geo = UnifiedBlackHoleClusterer(engine="geodesic", n_sinks=2)
    y_geo = geo.fit_predict(X)
    y_km = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)
    y_bha = UnifiedBlackHoleClusterer(engine="hatamlou_bha", n_clusters=2).fit_predict(X)

    assert adjusted_rand_score(y, y_geo) >= 0.90
    assert adjusted_rand_score(y, y_km) < 0.35
    assert adjusted_rand_score(y, y_bha) < 0.35
    assert geo.trajectories_ is not None
    assert geo.trajectories_.shape[1:] == X.shape


def test_asymmetric_lineage_auto_sinks_beats_kmeans() -> None:
    df = pd.read_csv(DATA_DIR / "synthetic_asymmetric_lineage.csv")
    X = df[["x1", "x2"]].to_numpy()
    y = df["true_label"].to_numpy()

    geo = UnifiedBlackHoleClusterer(engine="geodesic")
    y_geo = geo.fit_predict(X)
    y_km = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(X)

    ari_geo = adjusted_rand_score(y, y_geo)
    ari_km = adjusted_rand_score(y, y_km)

    assert len(geo.sinks_) == 3
    assert ari_geo >= 0.70
    assert ari_geo - ari_km >= 0.20


def test_noise_bridge_resilience_vs_dbscan_collapse() -> None:
    df = pd.read_csv(DATA_DIR / "synthetic_noise_bridges.csv")
    sub = df[df["f_bridge"] == 0.35]
    X = sub[["x1", "x2"]].to_numpy()
    y = sub["true_label"].to_numpy()

    y_db = DBSCAN(eps=0.32, min_samples=6).fit_predict(X)
    n_db = len(set(y_db.tolist()) - {-1})
    assert n_db == 1
    assert adjusted_rand_score(y, y_db) == 0.0

    geo = UnifiedBlackHoleClusterer(engine="geodesic")
    y_geo = geo.fit_predict(X)
    assert len(geo.sinks_) == 2
    assert adjusted_rand_score(y, y_geo) >= 0.95


def test_analytical_saddle_merger_boundary() -> None:
    rng = np.random.default_rng(42)
    delta_l, s0 = 2.0, 0.25
    sigma_crit = float(np.sqrt((delta_l / 2.0) ** 2 - s0**2))
    assert abs(sigma_crit - 0.9682458) < 1e-4

    X_sym = np.vstack(
        [
            rng.normal([-delta_l / 2.0, 0.0], s0, size=(400, 2)),
            rng.normal([delta_l / 2.0, 0.0], s0, size=(400, 2)),
        ]
    )
    xs = np.linspace(-2.0, 2.0, 401)
    axis_pts = np.column_stack([xs, np.zeros_like(xs)])

    _, _, u_below = compute_kde_potential(X_sym, eval_points=axis_pts, sigma=0.85)
    minima_below = np.where((u_below[1:-1] < u_below[:-2]) & (u_below[1:-1] < u_below[2:]))[0] + 1
    assert len(minima_below) == 2

    _, _, u_above = compute_kde_potential(X_sym, eval_points=axis_pts, sigma=1.10)
    minima_above = np.where((u_above[1:-1] < u_above[:-2]) & (u_above[1:-1] < u_above[2:]))[0] + 1
    assert len(minima_above) == 1


def test_pleiades_viscous_single_core_capture() -> None:
    df = pd.read_csv(DATA_DIR / "gaia_pleiades_kinematics.csv", dtype={"source_id": np.int64})
    X = df[["pmra_scaled", "pmdec_scaled", "plx_scaled"]].to_numpy()
    y = df["is_pleiades_hr24"].to_numpy()

    visc = UnifiedBlackHoleClusterer(engine="viscous", single_core_capture=True)
    y_visc = visc.fit_predict(X)
    y_km = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)

    ari_visc = adjusted_rand_score(y, y_visc)
    ari_km = adjusted_rand_score(y, y_km)
    assert ari_visc - ari_km >= 0.25


def test_newtonian_baselines_and_opytimizer_adapter() -> None:
    df = pd.read_csv(DATA_DIR / "synthetic_y_bifurcation.csv")
    X = df[["x1", "x2"]].to_numpy()
    y = df["true_label"].to_numpy()

    newt = UnifiedBlackHoleClusterer(
        engine="newtonian", G0=0.06, k_damp=0.50, n_steps=40, r_cutoff=1.2
    )
    y_newt = newt.fit_predict(X)
    assert y_newt.shape == y.shape
    assert newt.trajectories_ is not None
    assert newt.trajectories_.shape == (41, len(X), 2)
    assert len(newt.sinks_) >= 2

    df_table = run_baselines(X, y, n_clusters=3)
    assert set(["model", "ARI", "NMI", "n_clusters_found", "runtime_ms"]).issubset(df_table.columns)
    assert len(df_table) == 7

    labels_bha, centroids_bha, backend = run_opytimizer_bh(X, n_clusters=3, n_agents=10, n_iterations=15)
    assert labels_bha.shape == y.shape
    assert centroids_bha.shape == (3, 2)
    assert backend in {"opytimizer", "numpy_fallback"}
