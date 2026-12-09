"""Stage 3. Conformal prediction with conditional guarantees (Gibbs, Cherian and Candes, JRSSB 2025) for overlapping regime groups.
Function class: intercept + indicators of {congested now, weekday peak, office-day peak, rain in previous hour,
forecast-implied onset (free flow now, forecast < 45), near onset (free flow now, forecast 45 to 50), forecast-implied recovery}.
For every group-membership pattern x the half-width is u(x) = sup{s : s <= x'beta_s}, where beta_s solves the pinball-loss
regression (level 0.9) on the calibration scores plus the imputed point (x, s). Calibration scores are compressed to
at most 300 equal-count atoms per pattern (weighted LP) to keep the LP small; this is an approximation of the exact method.
Usage: python s3_gcc.py <results_dir>"""
import sys, os, numpy as np, pandas as pd
from scipy.optimize import linprog
import scipy.sparse as sp
R = sys.argv[1]; Z = np.load(os.path.join(R, 's1_preds.npz')); ALPHA, CONG, S, T = 0.1, 45.0, 100, 8832
H = {1: '15 min', 2: '30 min', 4: '60 min'}
def design(now, p, dow, tod, hol, prcp):
    pkf = ((dow >= 1) & (dow <= 5) & (hol == 0) & (((tod >= 24) & (tod <= 39)) | ((tod >= 60) & (tod <= 75)))).astype(int)
    office = pkf * ((dow >= 2) & (dow <= 4))
    cong = (now < CONG).astype(int); free = 1 - cong
    return np.column_stack([np.ones(len(now)), cong, pkf, office, (prcp > 0).astype(int), free * (p < CONG), free * ((p >= CONG) & (p < 50)), cong * (p >= CONG)]).astype(int), pkf
def pinball_fit(X, s, w, tau):
    n, d = X.shape
    c = np.concatenate([np.zeros(d), tau * w, (1 - tau) * w])
    I = sp.identity(n, format='csr'); A = sp.hstack([sp.csr_matrix(X), I, -I], format='csr')   # X beta + u - v = s
    r = linprog(c, A_eq=A, b_eq=s, bounds=[(None, None)] * d + [(0, None)] * (2 * n), method='highs')
    return r.x[:d]
def u_of(x, Xa, sa, wa, tau=1 - ALPHA, hi=60.0):
    def ok(s):
        beta = pinball_fit(np.vstack([Xa, x]), np.append(sa, s), np.append(wa, 1.0), tau)
        return s <= x @ beta + 1e-9
    lo = 0.0
    if not ok(lo): return 0.0
    if ok(hi): return hi
    for _ in range(14):
        mid = (lo + hi) / 2
        if ok(mid): lo = mid
        else: hi = mid
    return lo
rows = []
now_t, now_c = Z['test_speed'], Z['cal_speed']; st = Z['test_station'].astype(int)
rng = np.random.default_rng(0); BIDX = rng.integers(0, S, size=(500, S)); halfs = {}
for h in H:
    pc, pt, yc, y, mk = Z[f'cal_p{h}'], Z[f'test_p{h}'], Z[f'cal_y{h}'], Z[f'test_y{h}'], Z[f'mask{h}']
    Xc, pkc = design(now_c, pc, Z['cal_dow'], Z['cal_tod'], Z['cal_is_hol'], Z['cal_prcp'])
    Xt, pkt = design(now_t, pt, Z['test_dow'], Z['test_tod'], Z['test_is_hol'], Z['test_prcp'])
    ok = ~np.isnan(yc) & ~np.isnan(pc) & ~np.isnan(now_c); rc = np.abs(yc - pc)
    # compress calibration scores to weighted atoms per pattern
    keyc = (Xc * (2 ** np.arange(Xc.shape[1]))).sum(1); keyt = (Xt * (2 ** np.arange(Xt.shape[1]))).sum(1)
    XA, SA, WA = [], [], []
    for k in np.unique(keyc[ok]):
        idx = np.where((keyc == k) & ok)[0]; sc = np.sort(rc[idx])
        if len(sc) > 300:
            parts = np.array_split(sc, 300); sc = np.array([q.mean() for q in parts]); w = np.array([len(q) for q in parts], float)
        else: w = np.ones(len(sc))
        XA.append(np.repeat(Xc[idx[:1]], len(sc), 0)); SA.append(sc); WA.append(w)
    XA, SA, WA = np.vstack(XA), np.concatenate(SA), np.concatenate(WA)
    # the imputed point has weight 1 while atoms carry counts; scale nothing else
    u = {}
    for k in np.unique(keyt):
        x = Xt[np.where(keyt == k)[0][0]].astype(float); u[k] = u_of(x, XA.astype(float), SA, WA)
    hw = np.array([u[k] for k in keyt]); halfs[h] = hw
    lo, hi = pt - hw, pt + hw; cov = (y >= lo) & (y <= hi); wid = hi - lo
    wink = wid + (2 / ALPHA) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    onset = mk & (now_t >= CONG) & (y < CONG)
    pt_type = np.where(pkt == 0, 0, np.where((Z['test_dow'] >= 2) & (Z['test_dow'] <= 4), 2, 1))
    RG = {'all': mk, 'office-day peak': mk & (pt_type == 2), 'Mon/Fri peak': mk & (pt_type == 1), 'off-peak and weekend': mk & (pt_type == 0),
          'rain (previous hour)': mk & (Z['test_prcp'] > 0), 'congested now': mk & (now_t < CONG), 'free-flow now': mk & (now_t >= CONG),
          'onset': onset, 'recovery': mk & (now_t < CONG) & (y >= CONG), 'congested at t+h': mk & (y < CONG),
          'onset, forecast below 50': onset & (pt < 50), 'onset, forecast at least 50': onset & (pt >= 50)}
    for rn, k in RG.items():
        nk = np.bincount(st[k], minlength=S).astype(float); ck = np.bincount(st[k], weights=cov[k], minlength=S)
        b = ck[BIDX].sum(1) / np.maximum(nk[BIDX].sum(1), 1)
        rows.append([H[h], 'GCC (overlapping groups)', rn, int(k.sum()), float(cov[k].mean()), float(wid[k].mean()), float(np.nanmean(wink[k])), float(np.quantile(b, .025)), float(np.quantile(b, .975))])
    scv = pd.DataFrame({'s': st[mk], 'c': cov[mk]}).groupby('s').c.mean()
    print(H[h], 'patterns', len(u), 'atoms', len(SA), 'stations<0.85:', int((scv < 0.85).sum()), flush=True)
pd.DataFrame(rows, columns=['horizon', 'method', 'regime', 'n', 'coverage', 'width', 'interval_score', 'ci_lo', 'ci_hi']).round(4).to_csv(os.path.join(R, 's3_gcc.csv'), index=False)
print('STAGE3 DONE')
