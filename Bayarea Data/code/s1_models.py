"""Stage 1. Rebuild the feature table from the students' 15-minute PeMS table and refit LightGBM
(point forecast + 5%/95% quantile models) with the SAME features and hyper-parameters as the submitted paper.
Saves forecasts on calibration and test periods to results/s1_preds.npz so that stage 2 (interval methods) is fast.
Run from the repository root:  python s1_models.py <repo_root> <out_dir>"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd, duckdb, lightgbm as lgb
from pandas.tseries.holiday import USFederalHolidayCalendar
warnings.filterwarnings('ignore')
REPO, OUT = sys.argv[1], sys.argv[2]
os.chdir(REPO); os.makedirs(OUT, exist_ok=True)
TRAIN_START, CAL_START, TEST_START, TEST_END = '2023-01-08', '2024-07-01', '2024-10-01', '2025-01-01'
HORIZONS = {1: '15 min', 2: '30 min', 4: '60 min'}
SAMPLE_PCT = int(os.environ.get('E_SAMPLE_PCT', 25)); ALPHA = 0.10
LGB_PARAMS = dict(n_estimators=int(os.environ.get('E_TREES', 600)), learning_rate=0.05, num_leaves=63,
                  min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=-1, verbose=-1)
PEMS = 'data/processed/pems_d4.parquet'
con = duckdb.connect()
hol = pd.DataFrame({'d': USFederalHolidayCalendar().holidays('2023-01-01', '2024-12-31')}); con.register('hol', hol)
con.execute(f'''
CREATE OR REPLACE TABLE feat AS
WITH wx0 AS (SELECT site, ts_h, temp, prcp FROM read_csv_auto('data/raw/bayarea_weather_hourly.csv')),
wx AS (SELECT * FROM wx0 UNION ALL SELECT 'ALL' AS site, ts_h, AVG(temp) AS temp, MAX(prcp) AS prcp FROM wx0 GROUP BY ts_h),
p AS (SELECT p.station, p.ts, p.speed, p.total_flow AS flow, p.occupancy AS occ, p.Fwy, p.Lanes, s.site
      FROM '{PEMS}' p LEFT JOIN read_csv_auto('data/processed/station_site.csv') s USING (station)),
b AS (SELECT p.*, wx.temp, wx.prcp, CAST(p.ts AS DATE) IN (SELECT CAST(d AS DATE) FROM hol) AS is_hol
      FROM p LEFT JOIN wx ON wx.site = p.site AND wx.ts_h = date_trunc('hour', p.ts) - INTERVAL 1 HOUR)
SELECT station, ts, site, Fwy, Lanes, speed, flow, occ, temp, prcp,
       hour(ts) * 4 + minute(ts) // 15 AS tod,
       sin(2 * pi() * (hour(ts) * 4 + minute(ts) // 15) / 96) AS tod_sin,
       cos(2 * pi() * (hour(ts) * 4 + minute(ts) // 15) / 96) AS tod_cos,
       dayofweek(ts) AS dow, is_hol::INT AS is_hol,
       (dayofweek(ts) IN (2, 3, 4) AND NOT is_hol)::INT AS office,
       LAG(speed, 1) OVER w AS s_lag1, LAG(speed, 2) OVER w AS s_lag2, LAG(speed, 4) OVER w AS s_lag4,
       AVG(speed) OVER (w ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS s_ma1h,
       LAG(flow, 1) OVER w AS f_lag1, LAG(occ, 1) OVER w AS o_lag1,
       LAG(speed, 95) OVER w AS sn_1, LAG(speed, 94) OVER w AS sn_2, LAG(speed, 92) OVER w AS sn_4,
       LAG(speed, 671) OVER w AS wn_1, LAG(speed, 670) OVER w AS wn_2, LAG(speed, 668) OVER w AS wn_4,
       LEAD(speed, 1) OVER w AS y_1, LEAD(speed, 2) OVER w AS y_2, LEAD(speed, 4) OVER w AS y_4
FROM b WINDOW w AS (PARTITION BY station ORDER BY ts)''')
print(con.execute('SELECT COUNT(*), COUNT(DISTINCT station), MIN(ts), MAX(ts), AVG((temp IS NOT NULL)::INT) FROM feat').fetchall(), flush=True)
STATIONS = sorted(con.execute('SELECT DISTINCT station FROM feat').df().station.tolist())
BASE = ['speed', 'flow', 'occ', 's_lag1', 's_lag2', 's_lag4', 's_ma1h', 'f_lag1', 'o_lag1', 'temp', 'prcp',
        'tod', 'tod_sin', 'tod_cos', 'dow', 'office', 'is_hol', 'Lanes', 'Fwy', 'station_cat']
feats = lambda h: BASE + [f'sn_{h}', f'wn_{h}']
def load(where):
    df = con.execute(f'SELECT * FROM feat WHERE {where} ORDER BY station, ts').df()
    for c in df.columns:
        if str(df[c].dtype) in ('float64', 'Float64'): df[c] = df[c].astype('float32')
    df['station_cat'] = pd.Categorical(df['station'], categories=STATIONS)
    df['Fwy'] = pd.Categorical(df['Fwy'], categories=[101, 280, 880])
    return df.reset_index(drop=True)
train = load(f"ts >= '{TRAIN_START}' AND ts < '{CAL_START}' AND (hash(station::BIGINT * 100000000 + epoch(ts)::BIGINT) % 100) < {SAMPLE_PCT}")
cal = load(f"ts >= '{CAL_START}' AND ts < '{TEST_START}'"); test = load(f"ts >= '{TEST_START}' AND ts < '{TEST_END}'")
print(f'train {len(train):,} | cal {len(cal):,} | test {len(test):,}', flush=True)
assert len(train) > 1.2e6 and len(cal) == 883200 and len(test) == 883200

res = {}
def meta(df, tag):
    res[f'{tag}_station'] = pd.Categorical(df.station, categories=STATIONS).codes.astype(np.int16)
    for c in ['speed', 'tod', 'dow', 'is_hol', 'office', 'prcp', 'temp', 'flow', 'occ', 'sn_1', 'sn_2', 'sn_4', 'wn_1', 'wn_2', 'wn_4']:
        res[f'{tag}_{c}'] = df[c].to_numpy(np.float32)
    res[f'{tag}_fwy'] = df.Fwy.astype(int).to_numpy(np.int16)
    res[f'{tag}_ts'] = df.ts.astype('int64').to_numpy() // 10**9   # NOTE: coarse (value is microseconds / 1e9); not used downstream, timestamps are rebuilt from the grid index
    for h in HORIZONS: res[f'{tag}_y{h}'] = df[f'y_{h}'].to_numpy(np.float32)
meta(cal, 'cal'); meta(test, 'test')
mae = lambda a, b: float(np.mean(np.abs(a - b)))
for h in [4, 2, 1]:
    t1 = time.perf_counter(); d = train[train[f'y_{h}'].notna()]; X, y = d[feats(h)], d[f'y_{h}']
    m = lgb.LGBMRegressor(**LGB_PARAMS, random_state=0).fit(X, y)
    res[f'cal_p{h}'], res[f'test_p{h}'] = m.predict(cal[feats(h)]).astype(np.float32), m.predict(test[feats(h)]).astype(np.float32)
    mk = (test[f'y_{h}'].notna() & test['speed'].notna() & test[f'sn_{h}'].notna() & test[f'wn_{h}'].notna()).values
    res[f'mask{h}'] = mk
    print(f'h={h} point model {time.perf_counter()-t1:.0f}s | test MAE {mae(test[f"y_{h}"].values[mk], res[f"test_p{h}"][mk]):.4f} | persistence MAE {mae(test[f"y_{h}"].values[mk], test.speed.values[mk]):.4f}', flush=True)
    for nm, a in [('ql', ALPHA / 2), ('qu', 1 - ALPHA / 2)]:
        t1 = time.perf_counter()
        q = lgb.LGBMRegressor(**LGB_PARAMS, objective='quantile', alpha=a, random_state=0).fit(X, y)
        res[f'cal_{nm}{h}'], res[f'test_{nm}{h}'] = q.predict(cal[feats(h)]).astype(np.float32), q.predict(test[feats(h)]).astype(np.float32)
        print(f'h={h} {nm} {time.perf_counter()-t1:.0f}s', flush=True)
    np.savez_compressed(os.path.join(OUT, 's1_preds.npz'), **res)   # checkpoint after every horizon
print('STAGE1 DONE', flush=True)
