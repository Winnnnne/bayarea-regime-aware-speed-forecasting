"""Generate numbers.tex (macros) and table fragments for the manuscript from the saved result files. Usage: python build_tables.py <results> <paper_dir>"""
import sys, os, re, json, numpy as np, pandas as pd
R, P = sys.argv[1], sys.argv[2]
RN = {1: 'One', 2: 'Two', 5: 'Five', 10: 'Ten', 20: 'Twenty'}
HZ = {'15 min': 'A', '30 min': 'B', '60 min': 'C'}
MT = {'Marginal': 'Marg', 'Mondrian-4': 'Mond', 'CQR': 'Cqr', 'ACI': 'Aci', 'PID tracker': 'Pid', 'TAM': 'Tam', 'TAM-CQR': 'Tamcqr', 'GCC (overlapping groups)': 'Gcc'}
RG = {'all': 'All', 'office-day peak': 'Office', 'Mon/Fri peak': 'Monfri', 'off-peak and weekend': 'Offpeak', 'rain (previous hour)': 'Rain', 'congested now': 'Cong', 'free-flow now': 'Free',
      'onset': 'Onset', 'recovery': 'Recov', 'congested at t+h': 'Congfut', 'onset, forecast below 50': 'Onsetlow', 'onset, forecast at least 50': 'Onsethigh'}
m = pd.concat([pd.read_csv(f'{R}/s2_interval_methods.csv'), pd.read_csv(f'{R}/s3_gcc.csv')[pd.read_csv(f'{R}/s2_interval_methods.csv').columns]], ignore_index=True)
boot = pd.concat([pd.read_csv(f'{R}/s2_coverage_bootstrap.csv'), pd.read_csv(f'{R}/s3_gcc.csv').rename(columns={'coverage': 'coverage'})[['horizon', 'method', 'regime', 'coverage', 'ci_lo', 'ci_hi']]], ignore_index=True)
st = pd.read_csv(f'{R}/s2_interval_stations.csv'); alarms = pd.read_csv(f'{R}/s2_alarms_lb45.csv'); cost = pd.read_csv(f'{R}/s2_alert_cost.csv')
epi = json.load(open(f'{R}/s2_missed_onset_coding.json')); rq1 = pd.read_csv(f'{R}/s0_rq1_rerun.csv')
log3 = open(f'{R}/s3.log').read(); gcc_st = {HZ[h]: int(n) for h, n in re.findall(r'(\d+ min) patterns \d+ atoms \d+ stations<0.85: (\d+)', log3)}
Z = np.load(f'{R}/s1_preds.npz')
mac = {}
def put(k, v): mac[k] = v
for h, hk in zip([1, 2, 4], 'ABC'):
    mk = Z[f'mask{h}']; y = Z[f'test_y{h}']; a = np.abs(y - Z[f'test_p{h}'])[mk].mean(); b = np.abs(y - Z['test_speed'])[mk].mean()
    put(f'maeLgb{hk}', f'{a:.3f}'); put(f'maePers{hk}', f'{b:.3f}'); put(f'impPers{hk}', f'{(1 - a / b) * 100:.1f}'); put(f'nEval{hk}', f'{int(mk.sum()):,}'.replace(',', '{,}'))
for _, r in m.iterrows():
    for key, val, fmt in [('cov', r.coverage, '{:.3f}' if r.regime == 'all' else '{:.2f}'), ('wid', r.width, '{:.1f}'), ('score', r.interval_score, '{:.1f}'), ('n', r.n, '{:d}')]:
        put(f'{key}{RG[r.regime]}{MT[r.method]}{HZ[r.horizon]}', fmt.format(int(val)).replace(',', '{,}') if key == 'n' else fmt.format(val))
for _, r in boot.iterrows():
    if r.regime in RG:
        put(f'ciLo{RG[r.regime]}{MT[r.method]}{HZ[r.horizon]}', f'{r.ci_lo:.2f}'); put(f'ciHi{RG[r.regime]}{MT[r.method]}{HZ[r.horizon]}', f'{r.ci_hi:.2f}')
for _, r in st.iterrows(): put(f'stBelow{MT[r.method]}{HZ[r.horizon]}', str(int(r['stations_below_0.85'])))
for h, v in gcc_st.items(): put(f'stBelowGcc{h}', str(v))
for _, r in alarms.iterrows():
    k = f'{MT[r.method]}{HZ[r.horizon]}'; put(f'rec{k}', f'{r.recall:.2f}'); put(f'prec{k}', f'{r.precision:.2f}'); put(f'alm{k}', f'{r.alarms_per_station_day:.1f}'); put(f'nOnset{HZ[r.horizon]}', f'{int(r.n_onsets):,}'.replace(',', '{,}'))
RULE = {'Marginal': 'interval LB < 45: Marginal', 'Mondrian-4': 'interval LB < 45: Mondrian-4', 'ACI': 'interval LB < 45: ACI', 'PID tracker': 'interval LB < 45: PID tracker', 'TAM': 'interval LB < 45: TAM', 'CQR': 'interval LB < 45: CQR', 'TAM-CQR': 'interval LB < 45: TAM-CQR'}
def cget(h, rule, rho):
    s = cost[(cost.horizon == h) & (cost.rule == rule) & (cost.cost_ratio == rho)].cost_per_station_day
    return float(s.iloc[0])
def pget(h, rho):
    s = cost[(cost.horizon == h) & cost.rule.str.startswith('point forecast') & (cost.cost_ratio == rho)]
    return float(s.cost_per_station_day.iloc[0]), int(re.search(r'tau=(\d+)', s.rule.iloc[0]).group(1))
for h in ['15 min', '30 min', '60 min']:
    for rho in [1, 2, 5, 10, 20]:
        c, tau = pget(h, rho); put(f'costPoint{HZ[h]}R{RN[rho]}', f'{c:.1f}'); put(f'tau{HZ[h]}R{RN[rho]}', str(tau))
        for mn, rule in RULE.items(): put(f'cost{MT[mn]}{HZ[h]}R{RN[rho]}', f'{cget(h, rule, rho):.1f}')
put('redCqrVsMargRtwenty', f"{(1 - cget('60 min', RULE['CQR'], 20) / cget('60 min', RULE['Marginal'], 20)) * 100:.0f}")
put('redCqrVsPointRtwenty', f"{(1 - cget('60 min', RULE['CQR'], 20) / pget('60 min', 20)[0]) * 100:.0f}")
pr = pd.read_csv(f'{R}/s2_point_rule.csv')
for _, r in pr.iterrows():
    k = f'{HZ[r.horizon]}R{RN[int(r.cost_ratio)]}'; put(f'recPoint{k}', f'{r.recall:.2f}'); put(f'precPoint{k}', f'{r.precision:.2f}'); put(f'almPoint{k}', f'{r.alarms_per_station_day:.1f}')
# episode coding
CAT = ['recurring congestion at this time of week', 'severe drop below 30 mph', 'rain at forecast time', 'other transition']
for mn, tag in [('Marginal', 'Marg'), ('Mondrian-4', 'Mond'), ('CQR', 'Cqr'), ('TAM-CQR', 'Tamcqr')]:
    e = epi[mn]; put(f'missN{tag}', f"{e['n_missed']:,}".replace(',', '{,}')); put(f'missShare{tag}', f"{e['n_missed'] / e['n_onset'] * 100:.0f}")
    for c, ck in zip(CAT, ['Rec', 'Sev', 'Rain', 'Oth']):
        put(f'epiPct{ck}{tag}', f'{e[c] * 100:.0f}'); put(f'epiN{ck}{tag}', f"{int(round(e[c] * e['n_missed'])):,}".replace(',', '{,}'))
put('shareSurprise', f"{float(m[(m.horizon=='60 min')&(m.method=='Marginal')&(m.regime=='onset, forecast at least 50')].n.iloc[0]) / float(m[(m.horizon=='60 min')&(m.method=='Marginal')&(m.regime=='onset')].n.iloc[0]) * 100:.0f}")
for _, r in rq1.iterrows():
    k = {'Tue-Thu vs Mon/Fri': 'Office', 'rain vs dry, pooled': 'RainPool', 'rain vs dry, same month and hour': 'RainMatch'}[r.comparison] + ('Cong' if r.metric == 'cong' else 'Speed')
    put(f'rq{k}Grp', f'{r.group:.3f}' if r.metric == 'cong' else f'{r.group:.1f}'); put(f'rq{k}Ref', f'{r.reference:.3f}' if r.metric == 'cong' else f'{r.reference:.1f}')
    put(f'rq{k}Chg', f'{abs(r.change_pct):.1f}'); put(f'rq{k}St', str(int(r.stations_group_higher)))
mn = {k: v for k, v in mac.items()}
with open(f'{P}/numbers.tex', 'w') as f:
    f.write('% generated by build_tables.py from results/*.csv; do not edit by hand\n')
    for k, v in sorted(mn.items()): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
# ---------- tables
def cv(reg, mth, h='C'): return '\\cov%s%s%s' % (RG_[reg], MT_[mth], h)
RG_ = RG; MT_ = MT
order = ['Marginal', 'Mondrian-4', 'ACI', 'PID tracker', 'GCC (overlapping groups)', 'TAM', 'CQR', 'TAM-CQR']
names = {'Marginal': 'Marginal split', 'Mondrian-4': 'Mondrian-4', 'ACI': 'ACI', 'PID tracker': 'PID tracker', 'GCC (overlapping groups)': 'Conditional groups', 'TAM': 'TAM', 'CQR': 'CQR', 'TAM-CQR': 'TAM-CQR'}
L = ['\\begin{tabular}{llccccccc}\\toprule', 'No. & Method & All & Office peak & Rain & Congested now & Onset & Onset 95\\% interval & Below 0.85\\\\ \\midrule']
for i, k in enumerate(order, 1):
    t = MT[k]; sb = '\\stBelow%sC' % t
    L.append(f'{i} & {names[k]} & \\covAll{t}C & \\covOffice{t}C & \\covRain{t}C & \\covCong{t}C & \\covOnset{t}C & \\ciLoOnset{t}C\\ to \\ciHiOnset{t}C & {sb}\\\\')
L.append('\\bottomrule\\end{tabular}'); open(f'{P}/tab_coverage.tex', 'w').write('\n'.join(L))
L = ['\\begin{tabular}{llcccccc}\\toprule', 'No. & Alert rule & Recall & Precision & Alarms per day & Cost at 1 & Cost at 5 & Cost at 20\\\\ \\midrule']
rows = [('Point forecast, tuned threshold', 'Point', None)] + [(f'Lower bound of {names[k]}', MT[k], k) for k in ['Marginal', 'Mondrian-4', 'ACI', 'PID tracker', 'TAM', 'CQR']]
for i, (nm, t, k) in enumerate(rows, 1):
    if k is None:
        c = [f'\\costPointCR{RN[r]}' for r in [1, 5, 20]]; rec = prec = alm = 'n/a'
        # point-forecast rule: recall, precision and alarms at the threshold chosen for cost ratio 5 are in the run log; table reports cost only
        L.append(f'{i} & {nm} & \\recPointCRFive & \\precPointCRFive & \\almPointCRFive & {c[0]} & {c[1]} & {c[2]}\\\\')
    else:
        L.append(f'{i} & {nm} & \\rec{t}C & \\prec{t}C & \\alm{t}C & \\cost{t}CROne & \\cost{t}CRFive & \\cost{t}CRTwenty\\\\')
L.append('\\bottomrule\\end{tabular}'); open(f'{P}/tab_cost.tex', 'w').write('\n'.join(L))
L = ['\\begin{tabular}{llcccc}\\toprule', 'No. & Missed-onset type & Marginal & Mondrian-4 & CQR & TAM-CQR\\\\ \\midrule']
for i, (nm, ck) in enumerate([('Recurring congestion at this time of week', 'Rec'), ('Severe drop below 30 mph', 'Sev'), ('Rain at forecast time', 'Rain'), ('Other transition', 'Oth')], 1):
    L.append(f'{i} & {nm} & ' + ' & '.join(f'\\epiN{ck}{t} ({{\\epiPct{ck}{t}}}\\%)' for t in ['Marg', 'Mond', 'Cqr', 'Tamcqr']) + '\\\\')
L.append('5 & All missed onsets & ' + ' & '.join(f'\\missN{t} ({{\\missShare{t}}}\\%)' for t in ['Marg', 'Mond', 'Cqr', 'Tamcqr']) + '\\\\')
L.append('\\bottomrule\\end{tabular}'); open(f'{P}/tab_episodes.tex', 'w').write('\n'.join(L))
print(len(mn), 'macros'); print({k: mn[k] for k in ['maeLgbC', 'impPersC', 'covOnsetTamC', 'costCqrCRTwenty', 'redCqrVsMargRtwenty', 'redCqrVsPointRtwenty', 'shareSurprise', 'epiNSevMargC' if False else 'epiNSevMarg', 'epiNSevCqr']})
