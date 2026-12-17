# TESS Hybrid Anomaly Discovery & Multi-Sector Pixel Vetting Pipeline (v3)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

Unified GitHub + Zenodo open-science repository accompanying:

> **Makhlouf, S. (2026).** *A Hybrid Masked 1D-ResNet Autoencoder and Multi-Sector Pixel-Level Vetting Pipeline for Unsupervised Variability and Flare Discovery in TESS Full-Frame Images.*

## Key Results (TESS Northern CVZ Sector 41, N = 3,000)

| Method | Eclipse R@5% | Pulsator R@5% | Flare R@5% | Flare R@1% | Overall R@5% | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lomb–Scargle | 1.0000 | 1.0000 | 0.5200 | 0.2167 | 0.8400 | 0.9471 |
| 1D-ResNet AE Only | 1.0000 | 0.2400 | 0.7500 | 0.7267 | 0.6633 | 0.7585 |
| Classical Features + IF | 1.0000 | 1.0000 | 0.8100 | 0.8067 | 0.9367 | 0.9667 |
| **Hybrid v3 (This Work)** | **1.0000** | **1.0000** | **0.8400** | **0.8333** | **0.9467** | **0.9708** |

- **Empirical Sector PCA CBVs (4 modes):** Remove 50.2% of common-mode Sector 41 systematics.
- **Three-Sector Vetting Funnel (Top 150):** 51 known variables recovered (AAVSO VSX, Gaia DR3, SIMBAD); 72.7% (72/99) of uncatalogued candidates rejected in Sectors 54/55; 28.0% (7/25) of multi-sector survivors rejected as off-target blends in Sector 14 pixel maps (4/4 known VSX controls passed at 0.056–0.188 px).
- **Verified Yield:** **13 Gold On-Target Novel Variable and Superflaring Stars** (median offset 0.282 px / 5.9″), including two X-ray-emitting M dwarfs (`TIC 229796245`, `TIC 259266022`), a hot A-type variable (`TIC 235677998`), and a 7.16-hour eclipsing binary (`TIC 357050588`).

## Repository Structure (Auto-Ready for GitHub → Zenodo Release)

```text
tess-hybrid-anomaly-vetting/
├── .zenodo.json              # Automatically read by Zenodo upon GitHub Release
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── 01_pipeline_v3_sector41.py
│   └── 02_vetting_vsx_pixel_maps.py
├── catalogs/
│   ├── tess_v3_full_3000_catalog.csv
│   ├── tess_v3_top150_FINAL_vetted.csv
│   ├── tess_v3_GOLD_novel_discoveries.csv
│   ├── ablation_injection_recovery_v3.csv
│   └── summary_paper_metrics_FINAL.json
├── figures/
│   ├── fig1_v3_sector_cbvs.png
│   ├── fig2_v3_ablation_benchmark.png
│   ├── fig3_v3_gaia_hr_diagram.png
│   ├── fig4_v3_gold_novel_lightcurves.png
│   ├── fig5_v3_pixel_periodogram_vetting.png
│   └── fig6_v3_convergence_and_latent_space.png
└── manuscript/
    ├── Manuscript_Elsevier_TESS_Zotero_Live.docx   # Native Zotero live fields + OMML equations
    ├── references.bib
    ├── references.csl.json
    └── references.ris
```

## GitHub → Zenodo Automatic Archiving

1. Push the contents of this folder to `https://github.com/Sabir-Makhlouf/tess-hybrid-anomaly-vetting`.
2. In Zenodo (`Settings → GitHub`), flip the switch **ON** for this repository.
3. On GitHub, click **Releases → Create a new release** (tag `v1.0.0`).
4. Zenodo automatically reads `.zenodo.json`, archives the exact snapshot, and mints a permanent DOI.
