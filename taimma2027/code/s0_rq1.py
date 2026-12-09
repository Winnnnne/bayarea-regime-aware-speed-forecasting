"""Stage 0. Re-run the descriptive regime analysis (office-day and rain effects, weekday peaks) from the students' 15-minute table.
Usage: python s0_rq1.py <repo_root> <out_dir>.  Station is the unit of analysis; paired Wilcoxon across stations."""
import os, sys, numpy as np, pandas as pd, duckdb
from scipy.stats import wilcoxon
from pandas.tseries.holiday import USFederalHolidayCalendar
REPO, OUT = sys.argv[1], sys.argv[2]; os.chdir(REPO)
con = duckdb.connect(); con.register('hol', pd.DataFrame({'d': USFederalHolidayCalendar().holidays('2023-01-01', '2024-12-31')}))
con.execute('''CREATE VIEW base AS
WITH wx0 AS (SELECT site, ts_h, prcp FROM read_csv_auto('data/raw/bayarea_weather_hourly.csv')),
wx AS (SELECT * FROM wx0 UNION ALL SELECT 'ALL', ts_h, MAX(prcp) FROM wx0 GROUP BY ts_h),
p AS (SELECT p.station, p.ts, p.speed, COALESCE(s.site, 'ALL') AS site FROM 'data/processed/pems_d4.parquet' p
      LEFT JOIN read_csv_auto('data/processed/station_site.csv') s USING (station))
SELECT p.station, p.ts, p.speed, wx.prcp, dayofweek(p.ts) AS dow, hour(p.ts) AS hr, strftime(p.ts, '%Y-%m') AS ym, (p.speed < 45)::INT AS cong
FROM p LEFT JOIN wx ON wx.site = p.site AND wx.ts_h = date_trunc('hour', p.ts)
WHERE p.speed IS NOT NULL AND CAST(p.ts AS DATE) NOT IN (SELECT CAST(d AS DATE) FROM hol)
  AND dayofweek(p.ts) BETWEEN 1 AND 5 AND (hour(p.ts) BETWEEN 6 AND 9 OR hour(p.ts) BETWEEN 15 AND 18)''')
od = con.execute('''SELECT station, CASE WHEN dow IN (2,3,4) THEN 'office' ELSE 'monfri' END AS grp, AVG(speed) AS speed, AVG(cong) AS cong
                    FROM base GROUP BY 1, 2''').df().pivot(index='station', columns='grp')
rows = []
for m in ['cong', 'speed']:
    x, y = od[(m, 'office')], od[(m, 'monfri')]
    rows.append(['Tue-Thu vs Mon/Fri', m, len(x), x.mean(), y.mean(), (x.mean() / y.mean() - 1) * 100, int((x > y).sum()), wilcoxon(x, y).pvalue])
cell = con.execute('''SELECT station, ym, hr, CASE WHEN prcp > 0 THEN 'rain' ELSE 'dry' END AS grp, COUNT(*) AS n, AVG(speed) AS speed, AVG(cong) AS cong
                      FROM base WHERE prcp IS NOT NULL GROUP BY 1, 2, 3, 4''').df()
w = cell.pivot_table(index=['station', 'ym', 'hr'], columns='grp', values=['n', 'speed', 'cong']); w.columns = [f'{a}_{b}' for a, b in w.columns]; w = w.reset_index()
mt = w.dropna(subset=['speed_rain', 'speed_dry'])
def sm(d, metric, matched):
    out = {}
    for st, g in d.groupby('station'):
        if matched: wt = g['n_rain']; out[st] = (np.average(g[f'{metric}_rain'], weights=wt), np.average(g[f'{metric}_dry'], weights=wt))
        else:
            r, dr = g.dropna(subset=[f'{metric}_rain']), g.dropna(subset=[f'{metric}_dry'])
            out[st] = (np.average(r[f'{metric}_rain'], weights=r['n_rain']), np.average(dr[f'{metric}_dry'], weights=dr['n_dry']))
    return pd.DataFrame(out, index=['rain', 'dry']).T.dropna()
for label, d, matched in [('rain vs dry, pooled', w, False), ('rain vs dry, same month and hour', mt, True)]:
    for m in ['cong', 'speed']:
        s = sm(d, m, matched); x, y = s['rain'], s['dry']
        rows.append([label, m, len(s), x.mean(), y.mean(), (x.mean() / y.mean() - 1) * 100, int((x > y).sum()), wilcoxon(x, y).pvalue])
out = pd.DataFrame(rows, columns=['comparison', 'metric', 'n_stations', 'group', 'reference', 'change_pct', 'stations_group_higher', 'wilcoxon_p'])
out.to_csv(os.path.join(OUT, 's0_rq1_rerun.csv'), index=False); print(out.round(4).to_string())
