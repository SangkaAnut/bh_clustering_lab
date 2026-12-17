"""Instructor pipeline to prepare Gaia DR3 Pleiades kinematics + withheld HR photometry.

Supports:
  --mode live     Query ESA gaiadr3.gaia_source_lite & CDS VizieR J/A+A/686/A42
  --mode offline  Deterministic 1,500-star calibrated synthetic benchmark for sandboxes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _robust_scale_10_90(values: np.ndarray) -> np.ndarray:
    med = float(np.median(values))
    p10, p90 = np.percentile(values, [10.0, 90.0])
    span = max(float(p90 - p10), 1e-6)
    return (values - med) / span


def generate_offline_pleiades(seed: int = 42, n_total: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_pleiades = 260
    n_field = n_total - n_pleiades

    # Co-moving Pleiades core in (pmra, pmdec, parallax)
    pmra_p = rng.normal(20.0, 0.85, size=n_pleiades)
    pmdec_p = rng.normal(-45.5, 0.85, size=n_pleiades)
    plx_p = rng.normal(7.35, 0.30, size=n_pleiades)

    # Photometric main sequence for Pleiades members
    bp_rp_p = np.clip(rng.normal(1.25, 0.65, size=n_pleiades), 0.05, 3.10)
    abs_mag_p = 1.65 + 3.05 * bp_rp_p + rng.normal(0.0, 0.20, size=n_pleiades)

    # Diffuse Milky Way field stars along the same 5-degree sightline
    pmra_f = rng.normal(2.5, 13.5, size=n_field)
    pmdec_f = rng.normal(-12.0, 14.5, size=n_field)
    plx_f = rng.uniform(1.0, 10.8, size=n_field)

    bp_rp_f = rng.uniform(0.35, 2.75, size=n_field)
    abs_mag_f = rng.uniform(0.5, 11.5, size=n_field)

    pmra = np.concatenate([pmra_p, pmra_f])
    pmdec = np.concatenate([pmdec_p, pmdec_f])
    parallax = np.concatenate([plx_p, plx_f])
    bp_rp = np.concatenate([bp_rp_p, bp_rp_f])
    abs_mag_g = np.concatenate([abs_mag_p, abs_mag_f])
    is_pleiades = np.concatenate([np.ones(n_pleiades, dtype=int), np.zeros(n_field, dtype=int)])

    # Deterministic shuffle while keeping 19-digit int64 Gaia-style source_ids
    perm = rng.permutation(n_total)
    pmra = pmra[perm]
    pmdec = pmdec[perm]
    parallax = parallax[perm]
    bp_rp = bp_rp[perm]
    abs_mag_g = abs_mag_g[perm]
    is_pleiades = is_pleiades[perm]

    # 19-digit signed int64 identifiers (above 2^53 so float64 truncation would corrupt them)
    base_id = np.int64(652000000000000000) * np.int64(10)
    source_id = base_id + np.arange(1, n_total + 1, dtype=np.int64) * np.int64(1031)

    return pd.DataFrame(
        {
            "source_id": source_id.astype(np.int64),
            "pmra_scaled": _robust_scale_10_90(pmra),
            "pmdec_scaled": _robust_scale_10_90(pmdec),
            "plx_scaled": _robust_scale_10_90(parallax),
            "pmra": pmra,
            "pmdec": pmdec,
            "parallax": parallax,
            "bp_rp": bp_rp,
            "abs_mag_g": abs_mag_g,
            "is_pleiades_hr24": is_pleiades,
        }
    )


def fetch_live_pleiades() -> pd.DataFrame:
    from astroquery.gaia import Gaia
    from astroquery.vizier import Vizier

    adql = """
    SELECT TOP 15000 source_id, pmra, pmdec, parallax, phot_g_mean_mag, bp_rp
    FROM gaiadr3.gaia_source_lite
    WHERE 1=CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', 56.75, 24.1167, 5.0)
    )
    AND ruwe < 1.4
    AND parallax > 0.5
    AND pmra IS NOT NULL
    AND pmdec IS NOT NULL
    AND bp_rp IS NOT NULL
    AND phot_g_mean_mag IS NOT NULL
    """
    job = Gaia.launch_job_async(adql)
    gaia_df = job.get_results().to_pandas()
    gaia_df["source_id"] = gaia_df["source_id"].astype(np.int64)

    Vizier.ROW_LIMIT = -1
    viz = Vizier(columns=["GaiaDR3", "Prob", "inrt"])
    hr_tables = viz.query_constraints(catalog="J/A+A/686/A42/members", Name="Melotte_22")
    hr_df = hr_tables[0].to_pandas()
    hr_df["GaiaDR3"] = hr_df["GaiaDR3"].astype(np.int64)
    eligible = hr_df.loc[(hr_df["Prob"] >= 0.5) & (hr_df["inrt"] == 1), "GaiaDR3"]
    pleiades_ids = set(eligible.tolist())

    gaia_df["is_pleiades_hr24"] = gaia_df["source_id"].isin(pleiades_ids).astype(int)
    gaia_df["abs_mag_g"] = gaia_df["phot_g_mean_mag"] + 5.0 * np.log10(gaia_df["parallax"] / 100.0)
    gaia_df["pmra_scaled"] = _robust_scale_10_90(gaia_df["pmra"].to_numpy(dtype=np.float64))
    gaia_df["pmdec_scaled"] = _robust_scale_10_90(gaia_df["pmdec"].to_numpy(dtype=np.float64))
    gaia_df["plx_scaled"] = _robust_scale_10_90(gaia_df["parallax"].to_numpy(dtype=np.float64))

    cols = [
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
    ]
    return gaia_df[cols].dropna().reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Gaia DR3 Pleiades benchmark CSV.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "live":
        try:
            df = fetch_live_pleiades()
        except Exception as exc:
            print(f"Live Gaia/VizieR query failed ({exc}); falling back to calibrated offline table.")
            df = generate_offline_pleiades()
    else:
        df = generate_offline_pleiades()

    out_path = DATA_DIR / "gaia_pleiades_kinematics.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df)} rows, source_id dtype={df['source_id'].dtype})")


if __name__ == "__main__":
    main()
