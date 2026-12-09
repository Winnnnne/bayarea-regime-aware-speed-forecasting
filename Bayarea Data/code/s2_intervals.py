"""Stage 2. Interval methods, onset coverage, alert-cost analysis and failure-episode coding on the stage-1 forecasts.
Usage: python s2_intervals.py <results_dir>
Methods: marginal split conformal, Mondrian-4 (students' paper), CQR, ACI (gamma=0.005), PID-style tracker (P + I terms,
simplified after Angelopoulos et al. 2023), and two new calibrations that condition on the FORECAST-implied transition:
TAM (transition-aware Mondrian on absolute residuals) and TAM-CQR (the same groups on CQR scores)."""
import sys, os, json, time
import numpy as np, pandas as pd
R = sys.argv[1]; Z = np.load(os.path.join(R, 's1_preds.npz'))
ALPHA, CONG, H = 0.10, 45.0, {1: '15 min', 2: '30 min', 4: '60 min'}
S, T = 100, 8832
def qhat(r, a=ALPHA):
    r = np.sort(r[~np.isnan(r)]); n = len(r)
    return float(r[min(int(np.ceil((n + 1) * (1 - a))), n) - 1]) if n else np.nan
def peakflag(d, tag):
    return ((d[f'{tag}_dow'] >= 1) & (d[f'{tag}_dow'] <= 5) & (d[f'{tag}_is_hol'] == 0) &
            (((d[f'{tag}_tod'] >= 24) & (d[f'{tag}_tod'] <= 39)) | ((d[f'{tag}_tod'] >= 60) & (d[f'{tag}_tod'] <= 75)))).astype(int)
pk = {t: peakflag(Z, t) for t in ['cal', 'test']}
pt_type = np.where(pk['test'] == 0, 0, np.where(Z['test_dow'] >= 2, np.where(Z['test_dow'] <= 4, 2, 1), 1))
st_test = Z['test_station'].astype(int)
assert (st_test.reshape(S, T) == np.arange(S)[:, None]).all()

def groups_M4(now, pkf): return (now < CONG).astype(int) * 2 + pkf
def groups_TAM(now, p, pkf):
    cong = now < CONG
    band = np.where(cong, np.where(p < CONG, 3, 4), np.where(p < CONG, 0, np.where(p < 50, 1, 2)))
    return band * 2 + pkf
def mondrian_hw(rc, gc, gt, fb_c, fb_t, min_n=100):
    q = {g: (qhat(rc[gc == g]) if np.sum(~np.isnan(rc[gc == g])) >= min_n else np.nan) for g in np.unique(gc)}
    qf = {g: qhat(rc[fb_c == g]) for g in np.unique(fb_c)}
    hw = np.array([q.get(g, np.nan) for g in gt]); fb = np.array([qf[g] for g in fb_t])
    return np.where(np.isnan(hw), fb, hw)
def aci_hw(err, scores, h, gamma=0.005):
    sc = np.sort(scores[~np.isnan(scores)]); n = len(sc)
    E = err.reshape(S, T); a = np.full(S, ALPHA); half = np.empty((S, T)); miss = np.zeros((S, T)); known = ~np.isnan(E)
    for t in range(T):
        idx = np.clip(np.ceil((n + 1) * (1 - a)).astype(int) - 1, 0, n - 1); half[:, t] = sc[idx]
        miss[:, t] = known[:, t] & (E[:, t] > half[:, t])
        if t - h >= 0: a = a + gamma * (ALPHA - miss[:, t - h]) * known[:, t - h]
    return half.ravel()
def pid_hw(err, q0, h, eta, ki, sat=3.0):
    """quantile tracker (P) plus integral term of the accumulated miscoverage error (I), feedback delayed by h."""
    E = err.reshape(S, T); known = ~np.isnan(E); q = np.full(S, q0); acc = np.zeros(S)
    half = np.empty((S, T)); miss = np.zeros((S, T))
    for t in range(T):
        half[:, t] = np.maximum(q + ki * np.tanh(acc / sat) * q0, 0.1)
        miss[:, t] = known[:, t] & (E[:, t] > half[:, t])
        if t - h >= 0:
            e = (miss[:, t - h] - ALPHA) * known[:, t - h]
            q = np.maximum(q + eta * e, 0.1); acc = acc + e
    return half.ravel()

def regimes(h, now, y, mk, p):
    on = mk & (now >= CONG) & (y < CONG)
    return {'all': mk, 'office-day peak': mk & (pt_type == 2), 'Mon/Fri peak': mk & (pt_type == 1),
            'off-peak and weekend': mk & (pt_type == 0), 'rain (previous hour)': mk & (Z['test_prcp'] > 0),
            'congested now': mk & (now < CONG), 'free-flow now': mk & (now >= CONG),
            'onset': on, 'recovery': mk & (now < CONG) & (y >= CONG), 'congested at t+h': mk & (y < CONG),
            'onset, forecast below 50': on & (p < 50), 'onset, forecast at least 50': on & (p >= 50)}
rows, rows_st, boot_rows, alarm_rows, cost_rows, tune_rows, point_rows = [], [], [], [], [], [], []
rng = np.random.default_rng(0); BIDX = rng.integers(0, S, size=(500, S))
now = Z['test_speed']; n_days = T / 96; EPIS = {}
for h in H:
    t1 = time.perf_counter()
    y, yc = Z[f'test_y{h}'], Z[f'cal_y{h}']; p, pc = Z[f'test_p{h}'], Z[f'cal_p{h}']; mk = Z[f'mask{h}']
    ncal = Z['cal_speed']; rc = np.abs(yc - pc); et = np.abs(y - p)
    LO, HI = {}, {}
    q = qhat(rc); LO['Marginal'], HI['Marginal'] = p - q, p + q
    g4c, g4t = groups_M4(ncal, pk['cal']), groups_M4(now, pk['test'])
    hw = mondrian_hw(rc, g4c, g4t, g4c, g4t); LO['Mondrian-4'], HI['Mondrian-4'] = p - hw, p + hw
    lc, uc, lt, ut = Z[f'cal_ql{h}'], Z[f'cal_qu{h}'], Z[f'test_ql{h}'], Z[f'test_qu{h}']
    sc = np.maximum(lc - yc, yc - uc); Qc = qhat(sc); LO['CQR'], HI['CQR'] = lt - Qc, ut + Qc
    hw = aci_hw(np.where(mk, et, np.nan), rc, h); LO['ACI'], HI['ACI'] = p - hw, p + hw
    # PID hyper-parameters chosen on the calibration period only (online run, first 14 days as burn-in)
    Ec = np.where(~np.isnan(yc), rc, np.nan); q0 = qhat(rc)   # starting half-width: calibration quantile (hyper-parameters are tuned on the calibration period only)
    best = None
    for eta in [0.05, 0.2, 0.8]:
        for ki in [0.0, 0.1, 0.3]:
            Sc = 100; Tc = len(rc) // Sc
            Eg = Ec.reshape(Sc, Tc); known = ~np.isnan(Eg); qq = np.full(Sc, q0); acc = np.zeros(Sc); miss = np.zeros((Sc, Tc)); wsum = 0; cov = []
            for t in range(Tc):
                hwt = np.maximum(qq + ki * np.tanh(acc / 3.0) * q0, 0.1); miss[:, t] = known[:, t] & (Eg[:, t] > hwt)
                if t >= 96 * 14: wsum += np.nansum(2 * hwt * known[:, t] + 20 * np.maximum(Eg[:, t] - hwt, 0) * known[:, t]); cov.append(1 - miss[:, t].mean())
                if t - h >= 0:
                    e = (miss[:, t - h] - ALPHA) * known[:, t - h]; qq = np.maximum(qq + eta * e, 0.1); acc = acc + e
            tune_rows.append([H[h], eta, ki, wsum, float(np.mean(cov))])
            if best is None or wsum < best[0]: best = (wsum, eta, ki)
    hw = pid_hw(np.where(mk, et, np.nan), q0, h, best[1], best[2]); LO['PID tracker'], HI['PID tracker'] = p - hw, p + hw
    # new: transition-aware Mondrian on the forecast-implied transition
    gtc, gtt = groups_TAM(ncal, pc, pk['cal']), groups_TAM(now, p, pk['test'])
    hw = mondrian_hw(rc, gtc, gtt, g4c, g4t); LO['TAM'], HI['TAM'] = p - hw, p + hw
    Qg = {g: (qhat(sc[gtc == g]) if np.sum(gtc == g) >= 100 else np.nan) for g in np.unique(gtc)}
    Qf = {g: qhat(sc[g4c == g]) for g in np.unique(g4c)}
    qq = np.array([Qg.get(g, np.nan) for g in gtt]); qq = np.where(np.isnan(qq), np.array([Qf[g] for g in g4t]), qq)
    LO['TAM-CQR'], HI['TAM-CQR'] = lt - qq, ut + qq
    for gname in np.unique(gtc):
        tune_rows.append([H[h], 'TAM-CQR group (id, n_cal, CQR-score quantile)', int(gname), int((gtc == gname).sum()), float(Qg.get(gname, np.nan))])
    RG = regimes(h, now, y, mk, p)
    for name in LO:
        lo, hi = LO[name], HI[name]; cov = (y >= lo) & (y <= hi); wid = hi - lo
        wink = wid + (2 / ALPHA) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        for rn, k in RG.items():
            rows.append([H[h], name, rn, int(k.sum()), float(cov[k].mean()), float(wid[k].mean()), float(np.nanmean(wink[k]))])
        scv = pd.DataFrame({'s': st_test[mk], 'c': cov[mk]}).groupby('s').c.mean()
        rows_st.append([H[h], name, float(scv.min()), float(scv.median()), int((scv < 0.85).sum()), int((scv < 0.80).sum())])
        # station-cluster bootstrap of coverage in selected regimes
        for rn in ['all', 'office-day peak', 'rain (previous hour)', 'congested now', 'onset', 'recovery']:
            k = RG[rn]; nk = np.bincount(st_test[k], minlength=S).astype(float); ck = np.bincount(st_test[k], weights=cov[k], minlength=S)
            b = ck[BIDX].sum(1) / np.maximum(nk[BIDX].sum(1), 1)
            boot_rows.append([H[h], name, rn, float(ck.sum() / nk.sum()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))])
        # alarms: interval lower bound below 45 for a free-flowing station
        truth = RG['onset']; a = (lo < CONG) & (now >= CONG) & mk; tp = int((a & truth).sum()); fp = int((a & ~truth).sum()); fn = int((truth & ~a).sum())
        rec, prec = tp / max(truth.sum(), 1), tp / max(a.sum(), 1)
        alarm_rows.append([H[h], name, int(truth.sum()), rec, prec, 2 * rec * prec / max(rec + prec, 1e-9), a.sum() / (S * n_days)])
        for rho in [1, 2, 5, 10, 20]:
            cost_rows.append([H[h], 'interval LB < 45: ' + name, rho, (rho * fn + fp) / (S * n_days)])
    # point-forecast alarm with threshold chosen on the calibration period for each cost ratio
    onc = (ncal >= CONG) & (yc < CONG) & (~np.isnan(yc)) & (~np.isnan(pc)); frc = (ncal >= CONG) & (~np.isnan(yc))
    for rho in [1, 2, 5, 10, 20]:
        best_t, best_c = None, 1e18
        for tau in np.arange(40, 66, 1.0):
            a = (pc < tau) & frc; fn = int((onc & ~a).sum()); fp = int((a & ~onc).sum()); c = rho * fn + fp
            if c < best_c: best_c, best_t = c, tau
        a = (p < best_t) & (now >= CONG) & mk; truth = RG['onset']
        fn = int((truth & ~a).sum()); fp = int((a & ~truth).sum())
        cost_rows.append([H[h], f'point forecast < tau (tau chosen on calibration, tau={best_t:.0f})', rho, (rho * fn + fp) / (S * n_days)])
        tp = int((a & truth).sum()); point_rows.append([H[h], rho, best_t, tp / max(truth.sum(), 1), tp / max(a.sum(), 1), a.sum() / (S * n_days)])
    if h == 4:
        np.savez_compressed(os.path.join(R, 's2_h4_bounds.npz'), **{f'{m}_{b}': (LO if b == 'lo' else HI)[m].astype(np.float32) for m in ['Marginal', 'Mondrian-4', 'CQR', 'TAM-CQR'] for b in ['lo', 'hi']})
    if h == 4:   # coding of missed onsets (60 min): categories from information at forecast time, in priority order
        for name in ['Marginal', 'Mondrian-4', 'CQR', 'TAM-CQR']:
            miss = RG['onset'] & ~((y >= LO[name]) & (y <= HI[name]))
            wk = Z['test_wn_4']; sn = Z['test_sn_4']
            cat = np.where(Z['test_prcp'] > 0, 'rain at forecast time',
                  np.where((wk < CONG) | (sn < CONG), 'recurring congestion at this time of week',
                  np.where(y < 30, 'severe drop below 30 mph', 'other transition')))
            EPIS[name] = pd.Series(cat[miss]).value_counts(normalize=True).round(4).to_dict() | {'n_missed': int(miss.sum()), 'n_onset': int(RG['onset'].sum())}
    print(f'h={h} done {time.perf_counter()-t1:.0f}s best PID {best}', flush=True)
cols = ['horizon', 'method', 'regime', 'n', 'coverage', 'width', 'interval_score']
pd.DataFrame(rows, columns=cols).round(4).to_csv(os.path.join(R, 's2_interval_methods.csv'), index=False)
pd.DataFrame(rows_st, columns=['horizon', 'method', 'station_cov_min', 'station_cov_median', 'stations_below_0.85', 'stations_below_0.80']).round(4).to_csv(os.path.join(R, 's2_interval_stations.csv'), index=False)
pd.DataFrame(boot_rows, columns=['horizon', 'method', 'regime', 'coverage', 'ci_lo', 'ci_hi']).round(4).to_csv(os.path.join(R, 's2_coverage_bootstrap.csv'), index=False)
pd.DataFrame(alarm_rows, columns=['horizon', 'method', 'n_onsets', 'recall', 'precision', 'F1', 'alarms_per_station_day']).round(4).to_csv(os.path.join(R, 's2_alarms_lb45.csv'), index=False)
pd.DataFrame(cost_rows, columns=['horizon', 'rule', 'cost_ratio', 'cost_per_station_day']).round(4).to_csv(os.path.join(R, 's2_alert_cost.csv'), index=False)
pd.DataFrame(point_rows, columns=['horizon', 'cost_ratio', 'tau', 'recall', 'precision', 'alarms_per_station_day']).round(4).to_csv(os.path.join(R, 's2_point_rule.csv'), index=False)
pd.DataFrame(tune_rows).to_csv(os.path.join(R, 's2_tuning_log.csv'), index=False)
json.dump(EPIS, open(os.path.join(R, 's2_missed_onset_coding.json'), 'w'), indent=1)
print('STAGE2 DONE')
