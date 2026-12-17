"""Instructor pipeline to prepare Paul et al. (2015) 3D mouse hematopoiesis diffusion table.

Supports:
  --mode live     Process scanpy.datasets.paul15() with float64 precision & X_diffmap[:, 1:4]
  --mode offline  Deterministic 2,730-cell 3D branching fallback for sandboxes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _coarse_lineage(cluster_name: str) -> str:
    if cluster_name.startswith(("1Ery", "2Ery", "3Ery", "4Ery", "5Ery", "6Ery")):
        return "Erythroid"
    if cluster_name == "7MEP":
        return "Stem/MPP"
    if cluster_name == "19Lymph":
        return "Lymphoid"
    return "Myeloid"


def generate_offline_paul15(seed: int = 42, n_cells: int = 2730) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Match the 19 Paul15 sub-clusters and approximate proportions across 2,730 cells
    clusters = [
        ("7MEP", 170, "Stem/MPP"),
        ("1Ery", 150, "Erythroid"),
        ("2Ery", 160, "Erythroid"),
        ("3Ery", 160, "Erythroid"),
        ("4Ery", 170, "Erythroid"),
        ("5Ery", 170, "Erythroid"),
        ("6Ery", 170, "Erythroid"),
        ("8Mk", 120, "Myeloid"),
        ("9GMP", 160, "Myeloid"),
        ("10GMP", 160, "Myeloid"),
        ("11DC", 130, "Myeloid"),
        ("12Baso", 120, "Myeloid"),
        ("13Baso", 120, "Myeloid"),
        ("14Mo", 160, "Myeloid"),
        ("15Mo", 160, "Myeloid"),
        ("16Neu", 150, "Myeloid"),
        ("17Neu", 140, "Myeloid"),
        ("18Eos", 90, "Myeloid"),
        ("19Lymph", 70, "Lymphoid"),
    ]
    assert sum(c[1] for c in clusters) == n_cells

    dc_rows, fa_rows, p_labels, c_labels, root_flags = [], [], [], [], []
    gata1_vals, mpo_vals, irf8_vals = [], [], []

    for c_name, count, coarse in clusters:
        if coarse == "Stem/MPP":
            dc_center = np.array([0.00, 0.00, 0.00])
            fa_center = np.array([0.0, 0.0])
            gata1_mu, mpo_mu, irf8_mu = 1.2, 1.3, 0.6
        elif coarse == "Erythroid":
            stage = int(c_name[0]) / 6.0
            dc_center = np.array([-0.045 * stage, -0.025 * stage, 0.015 * stage])
            fa_center = np.array([-2.5 * stage, -1.6 * stage])
            gata1_mu, mpo_mu, irf8_mu = 2.0 + 2.2 * stage, 0.35, 0.2
        elif coarse == "Lymphoid":
            dc_center = np.array([0.005, 0.018, 0.048])
            fa_center = np.array([0.3, 2.4])
            gata1_mu, mpo_mu, irf8_mu = 0.25, 0.45, 1.4
        else:
            # Myeloid sub-branches (GMP -> Monocyte/DC vs Neutrophil/Baso/Mk)
            if "Mo" in c_name or "DC" in c_name:
                dc_center = np.array([0.042, 0.032, -0.015])
                fa_center = np.array([2.2, 1.8])
                gata1_mu, mpo_mu, irf8_mu = 0.3, 1.8, 3.1
            elif "Neu" in c_name or "GMP" in c_name:
                dc_center = np.array([0.046, -0.022, -0.018])
                fa_center = np.array([2.5, -1.2])
                gata1_mu, mpo_mu, irf8_mu = 0.35, 3.5, 1.1
            else:
                dc_center = np.array([0.024, -0.015, 0.020])
                fa_center = np.array([1.2, -1.9])
                gata1_mu, mpo_mu, irf8_mu = 0.8, 1.4, 0.7

        dc_pts = rng.normal(dc_center, [0.006, 0.005, 0.005], size=(count, 3))
        fa_pts = rng.normal(fa_center, [0.35, 0.35], size=(count, 2))
        dc_rows.append(dc_pts)
        fa_rows.append(fa_pts)
        p_labels.extend([c_name] * count)
        c_labels.extend([coarse] * count)
        root_flags.extend([1 if (c_name == "7MEP" and i == 0) else 0 for i in range(count)])

        gata1_vals.append(np.clip(rng.normal(gata1_mu, 0.35, size=count), 0.0, None))
        mpo_vals.append(np.clip(rng.normal(mpo_mu, 0.35, size=count), 0.0, None))
        irf8_vals.append(np.clip(rng.normal(irf8_mu, 0.35, size=count), 0.0, None))

    dc_arr = np.vstack(dc_rows)
    fa_arr = np.vstack(fa_rows)
    return pd.DataFrame(
        {
            "dc1": dc_arr[:, 0],
            "dc2": dc_arr[:, 1],
            "dc3": dc_arr[:, 2],
            "fa1": fa_arr[:, 0],
            "fa2": fa_arr[:, 1],
            "lineage_coarse": c_labels,
            "paul15_cluster": p_labels,
            "is_root_stem": root_flags,
            "Gata1": np.concatenate(gata1_vals),
            "Mpo": np.concatenate(mpo_vals),
            "Irf8": np.concatenate(irf8_vals),
        }
    )


def fetch_live_paul15() -> pd.DataFrame:
    import scanpy as sc

    adata = sc.datasets.paul15()
    adata.X = adata.X.astype("float64")
    sc.pp.recipe_zheng17(adata)
    sc.tl.pca(adata, svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=4, n_pcs=20)
    sc.tl.diffmap(adata)
    sc.tl.draw_graph(adata)

    # Column 0 of X_diffmap is the constant steady-state eigenvector; export columns 1:4
    diff_coords = adata.obsm["X_diffmap"][:, 1:4]
    fa_coords = adata.obsm["X_draw_graph_fa"][:, :2]
    clusters = adata.obs["paul15_clusters"].astype(str).tolist()
    coarse = [_coarse_lineage(c) for c in clusters]
    iroot = int(adata.uns.get("iroot", 0))
    is_root = np.zeros(adata.n_obs, dtype=int)
    is_root[iroot] = 1

    raw = sc.datasets.paul15()
    raw.X = raw.X.astype("float64")
    sc.pp.normalize_total(raw, target_sum=1e4)
    sc.pp.log1p(raw)

    def _gene_expr(gene: str) -> np.ndarray:
        if gene in raw.var_names:
            val = raw[:, gene].X
            return np.asarray(val.todense() if hasattr(val, "todense") else val).ravel()
        return np.zeros(adata.n_obs, dtype=np.float64)

    return pd.DataFrame(
        {
            "dc1": diff_coords[:, 0],
            "dc2": diff_coords[:, 1],
            "dc3": diff_coords[:, 2],
            "fa1": fa_coords[:, 0],
            "fa2": fa_coords[:, 1],
            "lineage_coarse": coarse,
            "paul15_cluster": clusters,
            "is_root_stem": is_root,
            "Gata1": _gene_expr("Gata1"),
            "Mpo": _gene_expr("Mpo"),
            "Irf8": _gene_expr("Irf8"),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Paul15 3D hematopoiesis benchmark CSV.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "live":
        try:
            df = fetch_live_paul15()
        except Exception as exc:
            print(f"Live Scanpy paul15 preparation failed ({exc}); falling back to offline table.")
            df = generate_offline_paul15()
    else:
        df = generate_offline_paul15()

    out_path = DATA_DIR / "hematopoiesis_paul15_3d.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
