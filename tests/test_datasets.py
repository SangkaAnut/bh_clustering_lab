"""Verification tests for all 7 generated CSV datasets and data integrity rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

EXPECTED_DATASETS = {
    "synthetic_moons.csv": ["x1", "x2", "true_label"],
    "synthetic_anisotropic.csv": ["x1", "x2", "true_label"],
    "synthetic_y_bifurcation.csv": ["x1", "x2", "true_label"],
    "synthetic_asymmetric_lineage.csv": ["x1", "x2", "true_label"],
    "synthetic_noise_bridges.csv": ["x1", "x2", "f_bridge", "true_label"],
    "gaia_pleiades_kinematics.csv": [
        "source_id",
        "pmra_scaled",
        "pmdec_scaled",
        "plx_scaled",
        "pmra",
        "pmdec",
        "parallax",
        "bp_rp",
        "abs_mag_g",
        "is_pleiades_hr24",
    ],
    "hematopoiesis_paul15_3d.csv": [
        "dc1",
        "dc2",
        "dc3",
        "fa1",
        "fa2",
        "lineage_coarse",
        "paul15_cluster",
        "is_root_stem",
        "Gata1",
        "Mpo",
        "Irf8",
    ],
}


def test_all_seven_datasets_exist_with_no_nans() -> None:
    for fname, expected_cols in EXPECTED_DATASETS.items():
        path = DATA_DIR / fname
        assert path.exists(), f"Missing dataset: {path}"
        df = pd.read_csv(path)
        assert len(df) > 0
        for col in expected_cols:
            assert col in df.columns, f"Missing column {col} in {fname}"
            assert not df[col].isna().any(), f"Found NaNs in {fname}:{col}"


def test_gaia_source_id_int64_precision_preserved() -> None:
    path = DATA_DIR / "gaia_pleiades_kinematics.csv"
    df_int = pd.read_csv(path, dtype={"source_id": np.int64})
    df_str = pd.read_csv(path, dtype={"source_id": str})

    assert df_int["source_id"].dtype == np.int64
    assert len(df_int) == 1500
    assert df_int["source_id"].min() >= 10**18
    # Exact string-to-int64 round-trip confirms no float64 truncation
    assert all(str(i) == s for i, s in zip(df_int["source_id"], df_str["source_id"]))
    assert df_int["source_id"].nunique() == len(df_int)


def test_hematopoiesis_paul15_shape_and_markers() -> None:
    df = pd.read_csv(DATA_DIR / "hematopoiesis_paul15_3d.csv")
    assert len(df) == 2730
    assert df["is_root_stem"].sum() == 1
    assert set(df["lineage_coarse"].unique()) == {"Stem/MPP", "Erythroid", "Myeloid", "Lymphoid"}
