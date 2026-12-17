"""Quantitative clustering baseline runner and scoring utilities."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans, MeanShift, estimate_bandwidth
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .solvers import UnifiedBlackHoleClusterer


def evaluate_clustering(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute ARI, NMI, and non-noise cluster count for predicted labels."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    unique = set(np.unique(y_p).tolist()) - {-1}
    return {
        "ARI": float(adjusted_rand_score(y_t, y_p)),
        "NMI": float(normalized_mutual_info_score(y_t, y_p)),
        "n_clusters_found": int(len(unique)),
    }


def run_baselines(
    X: np.ndarray,
    y_true: np.ndarray,
    n_clusters: int | None = None,
    dbscan_eps: float = 0.32,
    dbscan_min_samples: int = 6,
    bh_kwargs: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Benchmark KMeans, DBSCAN, MeanShift, and UnifiedBlackHoleClusterer engines.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input feature matrix.
    y_true : ndarray of shape (n_samples,)
        Ground-truth or reference labels used strictly for scoring.
    n_clusters : int, optional
        Number of clusters for KMeans and Hatamlou BHA. Defaults to number of unique
        labels in ``y_true``.
    dbscan_eps : float, default=0.32
        Neighborhood radius for ``DBSCAN``.
    dbscan_min_samples : int, default=6
        Core point threshold for ``DBSCAN``.
    bh_kwargs : dict[str, dict], optional
        Optional per-engine keyword overrides keyed by engine name.

    Returns
    -------
    pandas.DataFrame
        Table with columns ``model``, ``ARI``, ``NMI``, ``n_clusters_found``, ``runtime_ms``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y_true)
    k = int(len(np.unique(y_arr))) if n_clusters is None else int(n_clusters)
    overrides = bh_kwargs or {}

    try:
        ms_bw = float(estimate_bandwidth(X_arr, quantile=0.2, n_samples=min(500, len(X_arr))))
        if ms_bw <= 1e-6:
            ms_bw = None
    except Exception:
        ms_bw = None

    estimators: list[tuple[str, Any]] = [
        ("KMeans", KMeans(n_clusters=k, n_init=10, random_state=42)),
        ("DBSCAN", DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)),
        ("MeanShift", MeanShift(bandwidth=ms_bw, bin_seeding=False)),
        (
            "HatamlouBHA",
            UnifiedBlackHoleClusterer(
                engine="hatamlou_bha", n_clusters=k, **overrides.get("hatamlou_bha", {})
            ),
        ),
        (
            "NewtonianGravity",
            UnifiedBlackHoleClusterer(engine="newtonian", **overrides.get("newtonian", {})),
        ),
        (
            "ViscousWell",
            UnifiedBlackHoleClusterer(engine="viscous", **overrides.get("viscous", {})),
        ),
        (
            "GeodesicBlackHole",
            UnifiedBlackHoleClusterer(engine="geodesic", **overrides.get("geodesic", {})),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, est in estimators:
        t0 = time.perf_counter()
        y_pred = est.fit_predict(X_arr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = evaluate_clustering(y_arr, y_pred)
        rows.append(
            {
                "model": name,
                "ARI": round(metrics["ARI"], 4),
                "NMI": round(metrics["NMI"], 4),
                "n_clusters_found": metrics["n_clusters_found"],
                "runtime_ms": round(elapsed_ms, 2),
            }
        )

    return pd.DataFrame(rows)
