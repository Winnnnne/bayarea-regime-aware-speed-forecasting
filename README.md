# Average Coverage Hides Congestion: Regime-Aware Evaluation of Freeway Speed Forecasting in the San Francisco Bay Area

Code and derived results for the paper submitted to **TAIMMA 2027** (First International Conference on Transformative Applied Informatics and Mixed-Methods Analytics, Springer CCIS).

**Authors:** Vu Nguyen, Tuan Anh Tran, Thu Le (FPT University, Ho Chi Minh City, Viet Nam)


## TAIMMA 2027 version

The folder [`Bayarea Data/`](Bayarea%20Data/) holds the code, results and figures of the follow-up paper *A Regime-Resolved and Cost-Aware Calibration Methodology for Freeway Speed Forecasts at Congestion Onsets in the San Francisco Bay Area*, which reuses the data and split of this evaluation and adds transition-aware Mondrian calibration, conformal PID control, conditional-guarantee calibration, alert cost analysis and a coding of missed onsets. See [`Bayarea Data/README.md`](Bayarea%20Data/README.md).

## What the paper does

Using 15-minute Caltrans PeMS data from 100 stations on US-101, I-280 and I-880 (2023–2024, 7.0 million records) joined with hourly weather from three airport stations (SJC, SFO, OAK), the paper

- quantifies how office days (Tuesday–Thursday) and rain change weekday-peak congestion, with station-level paired tests; rain is compared with dry hours of the same month and hour, and the office-day effect with January–June 2017 at 23 stations shared with PEMS-BAY (RQ1);
- compares ten forecasting approaches at 15, 30 and 60 minutes (including a GRU network, adjacent-station features and zero-shot Chronos-Bolt small and base), transfer to unseen stations and corridors, and a feature ablation (RQ2);
- shows that marginal split conformal intervals that reach 0.895 coverage overall cover only 0.46 of outcomes under congestion, and compares six interval methods: Mondrian calibration restores coverage in the regimes it conditions on but not at congestion onsets, conformalized quantile regression covers most onsets with the best interval score, and adaptive conformal inference equalises stations but not regimes; it also evaluates congestion-onset warnings against calendar baselines (RQ3).

## Repository layout

```
notebooks/
  01_data_weather_rq1.ipynb   data check, NOAA weather, station coordinates, weather join, RQ1, 2017 reference   (Tables 1-2)
  02_experiments.ipynb        features, models (incl. GRU, neighbours), ablation, transfer, interval methods, onset, Chronos   (Tables 3-7, Fig. 2)
data/
  raw/bayarea_weather_hourly.csv      hourly weather for SJC, SFO, OAK (created by notebook 01)
  raw/d04_vds_meta.csv                PeMS District 4 station configuration used in the paper (accessed Dec 2026)
  processed/station_site.csv          station -> nearest airport (created by notebook 01)
  processed/pems_d4.parquet           15-minute PeMS table (download from the release, see below; not tracked)
  raw/PEMS-BAY.csv                    2017 reference (downloaded by notebook 01 from Zenodo; not tracked, 86 MB)
report/                               all tables (CSV), JSON summaries and figures produced by the notebooks
paper/main.tex                        LaTeX source of the submitted paper (Springer LNCS)
paper/fig_coverage_heatmap.png        Fig. 2 (copy of report/fig_coverage_heatmap.png)
```

### Where each result in the paper comes from

| Paper | File in `report/` | Notebook |
|---|---|---|
| Table 2 (office day, rain) | `table_rq1_revised.csv`, `table_rq1_rain_matched.csv` | 01 |
| Table 2, bottom block (2017 reference) | `prepandemic_summary.json`, `table_prepandemic_officeday.csv` | 01 |
| Rain hours in calibration and test (Discussion) | `table_rain_hours_cal_test.csv` | 01 |
| Table 3 (point accuracy) | `table_e1_main.csv`, `table_e1_wilcoxon.csv`, `table_e10_neighbours.csv`, `table_e11_gru.csv`, `e_summary.json`, `e10_summary.json`, `e11_summary.json` | 02 |
| Table 4 (Chronos-Bolt) | `table_e6_chronos.csv`, `table_e12_chronos_base.csv`, `e12_summary.json` | 02 |
| Table 5 (spatial transfer) | `table_e3_unseen.csv`, `table_e3_unseen_stations.csv`, `table_e8_corridor.csv`, `e8_summary.json` | 02 |
| Table 6 (ablation) | `table_e2_ablation.csv` | 02 |
| Fig. 2 and Section 6.3 (interval methods) | `table_e4_regimes_conformal.csv`, `table_e9_interval_methods.csv`, `table_e9_interval_stations.csv`, `e9_summary.json`, `fig_coverage_heatmap.png` | 02 |
| Table 7 (onset warning) | `table_e5_onset.csv`, `table_e7_onset_baselines.csv`, `e7_summary.json` | 02 |

## Data

| Data | Source | How to obtain |
|---|---|---|
| Traffic, 15-minute means of PeMS 5-minute station data, 100 stations, 2023–2024 | Caltrans Performance Measurement System (PeMS), District 4, https://pems.dot.ca.gov | `pems_d4.parquet` (about 54 MB) is attached to the [v1.0 release](https://github.com/Winnnnne/bayarea-regime-aware-speed-forecasting/releases/tag/v1.0). Place it in `data/processed/`. |
| Hourly temperature and precipitation, SJC (USW00023293), SFO (USW00023234), OAK (USW00023230) | NOAA NCEI Global Historical Climatology Network-hourly (GHCNh), doi:10.25921/jp3d-3v19 | Downloaded automatically by notebook 01; a copy is in `data/raw/`. |
| Pre-pandemic reference, PEMS-BAY (5-minute speeds, 325 sensors, 1 Jan – 30 Jun 2017) | Li et al. (ICLR 2018), public copy on Zenodo, record 4264005 | Downloaded automatically by notebook 01 to `data/raw/PEMS-BAY.csv`. |
| Station coordinates | PeMS VDS configuration file, https://pems.dot.ca.gov/feeds/vds_config.xml | The file reflects the current network, so the version used in the paper is kept in `data/raw/d04_vds_meta.csv`. |

The 100 stations are the mainline stations with the lowest identifiers (400000–400372) on the three freeways; they were selected, not sampled at random, and each has valid speeds in 99.9% of its 15-minute intervals.

The weather file is converted from UTC to Pacific local time (including daylight saving time) and aggregated to one row per airport and hour. NOAA data in this repository are processed and are not the original NOAA files.

```bash
# from the repository root
mkdir -p data/processed
curl -L -o data/processed/pems_d4.parquet \
  https://github.com/Winnnnne/bayarea-regime-aware-speed-forecasting/releases/download/v1.0/pems_d4.parquet
```

## How to run

**Google Colab (as used for the paper).** Copy the repository folder to Google Drive, open the notebooks with Colab and run them in order. Each notebook mounts Drive and moves to the project folder; by default this is `/content/drive/MyDrive/bayarea`. Set the environment variable `PROJ` to use another folder.

**Locally.**

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/01_data_weather_rq1.ipynb --output-dir report_runs
jupyter nbconvert --to notebook --execute notebooks/02_experiments.ipynb --output-dir report_runs
```

The notebooks detect when they are started from `notebooks/` and switch to the repository root, so all paths are relative to the root.

| Step | Runtime (CPU-only Colab) |
|---|---|
| 01 | a few minutes |
| 02 | about one hour |

Setting `E_SAMPLE_PCT=10` makes notebook 02 faster, but the numbers will then differ slightly from the paper.

## Experimental protocol

- Training 2023-01-08 to 2024-06-30, calibration 2024-07-01 to 2024-09-30, test 2024-10-01 to 2024-12-31 (92 days).
- Ridge and LightGBM are trained on a deterministic 25% subsample of training rows (hash of station and timestamp).
- LightGBM: 600 trees, learning rate 0.05, 63 leaves, min 50 samples per leaf, 0.8 row and column subsampling, seeds 0, 1, 2.
- Forecasting features use the weather of the previous hour; only target columns look ahead.
- Significance tests are paired Wilcoxon tests with the station as the unit of analysis.
- All reported numbers are collected in `report/e_summary.json`.

## Main results (test period)

| Horizon | Persistence MAE | LightGBM MAE | Marginal coverage, congested | Mondrian coverage, congested |
|---|---|---|---|---|
| 15 min | 1.335 | 1.145 | 0.500 | 0.906 |
| 30 min | 1.998 | 1.612 | 0.448 | 0.906 |
| 60 min | 2.917 | 1.986 | 0.457 | 0.900 |

## Citation

If you use this code, please cite the paper (citation details will be added after publication).

## License

Code: MIT (see `LICENSE`). Traffic data: Caltrans PeMS. Weather data: NOAA NCEI.
