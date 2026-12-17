---
name: rebuild-datasets-and-verify
description: Regenerates all synthetic and offline CSV datasets, validates the Colab notebook, and runs the full pytest suite.
---

# Rebuild Datasets and Verify Mini-Project

Follow these steps whenever solver parameters, synthetic dataset geometries, or notebook cells are updated:

1. Regenerate all five synthetic CSV datasets:
   ```bash
   python3 scripts/generate_synthetic_datasets.py
   ```
2. Regenerate the offline calibrated Gaia Pleiades and Paul15 hematopoiesis datasets:
   ```bash
   python3 scripts/instructor_prepare_gaia_pleiades.py --mode offline
   python3 scripts/instructor_prepare_hematopoiesis.py --mode offline
   ```
3. Run the full quantitative pytest verification suite:
   ```bash
   PYTHONPATH=src pytest -v
   ```
4. Validate the Colab notebook schema (`nbformat` v4):
   ```bash
   python3 -c "import nbformat; nb = nbformat.read('notebooks/FirstYear_BlackHole_Clustering_Lab.ipynb', as_version=4); nbformat.validate(nb); print('NBFORMAT_OK')"
   ```
5. Confirm all 7 CSV files exist in `data/` with zero missing feature values and `int64` Gaia `source_id` integers preserved.
