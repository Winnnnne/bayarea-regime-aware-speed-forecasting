"""Result figures from saved results. Fig 2: (a) dumbbell of overall versus onset coverage, (b) alert cost against cost ratio.
Fig 3: three failure episodes (one per rule-based category). Usage: python s4_figs.py <results_dir> <figs_dir>"""
import warnings; warnings.filterwarnings('ignore')
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figlib9 import *
from matplotlib.lines import Line2D
plt.rcParams['font.family'] = ['Inter', 'DejaVu Sans']
R, F = sys.argv[1], sys.argv[2]
m = pd.read_csv(f'{R}/s2_interval_methods.csv'); g = pd.read_csv(f'{R}/s3_gcc.csv') if os.path.exists(f'{R}/s3_gcc.csv') else None
if g is not None: m = pd.concat([m, g[m.columns]], ignore_index=True)
c = pd.read_csv(f'{R}/s2_alert_cost.csv')
AMBER = '#E3B04B'; TEAL = '#4FB3B8'
# ---------- Fig 2
fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.46))
d = m[m.horizon == '60 min']
order = ['Marginal', 'Mondrian-4', 'ACI', 'PID tracker'] + (['GCC (overlapping groups)'] if g is not None else []) + ['TAM', 'CQR', 'TAM-CQR']
lab = {'GCC (overlapping groups)': 'Conditional groups'}
allc = [d[(d.method == k) & (d.regime == 'all')].coverage.iloc[0] for k in order]
onc = [d[(d.method == k) & (d.regime == 'onset')].coverage.iloc[0] for k in order]
y = np.arange(len(order))[::-1]
for yi, x0, x1 in zip(y, allc, onc): a.plot([x1, x0], [yi, yi], color=SKY, lw=2.2, zorder=1, solid_capstyle='round')
a.scatter(allc, y, s=34, facecolor='white', edgecolor=SKYD, lw=1.3, zorder=3)
a.scatter(onc, y, s=34, facecolor=TERRA, edgecolor=TERRA, zorder=3)
for yi, x1 in zip(y, onc): a.text(x1 - 0.025, yi, f'{x1:.2f}', ha='right', va='center', fontsize=6.6)
a.axvline(0.90, color=MINTD, lw=0.9, ls=(0, (3, 2)), zorder=0)
a.set_yticks(y); a.set_yticklabels([lab.get(k, k) for k in order], fontsize=7); a.set_xlim(0.0, 1.0); a.set_ylim(-0.7, len(order) - 0.3)
a.set_xlabel('Coverage of 90% intervals at 60 min', fontsize=7.4); a.tick_params(labelsize=7); despine(a)
a.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=SKYD, mew=1.3, ms=5, label='All intervals'), Line2D([], [], marker='o', ls='', color=TERRA, ms=5, label='Congestion onsets')],
         loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, fontsize=6.8, handletextpad=0.3, columnspacing=1.2)
a.text(-0.40, 1.04, '(a)', transform=a.transAxes, fontsize=8, ha='left', va='bottom')
rules = [('Point forecast, threshold tuned', 'point forecast', SKYD, 'o'), ('Marginal lower bound', 'Marginal', MINTD, 's'), ('PID tracker lower bound', 'PID tracker', AMBER, '^'),
         ('TAM lower bound', ': TAM', ROSED, 'D'), ('CQR lower bound', ': CQR', TEAL, 'v')]
cd = c[c.horizon == '60 min']; ratios = [1, 2, 5, 10, 20]
for nm, key, col, mk in rules:
    sub = cd[cd.rule.str.contains(key, regex=False) & (~cd.rule.str.contains('TAM-CQR') if key == ': TAM' else True)]
    ys = [sub[sub.cost_ratio == r].cost_per_station_day.dropna().iloc[0] for r in ratios]
    b.plot(ratios, ys, color=col, marker=mk, ms=3.6, lw=1.3, label=nm)
b.set_xscale('log'); b.set_xticks(ratios); b.set_xticklabels([str(r) for r in ratios]); b.minorticks_off()
b.set_xlabel('Cost of a missed onset relative to a false alarm', fontsize=7.4); b.set_ylabel('Cost per station and day', fontsize=7.4)
b.tick_params(labelsize=7); despine(b); b.set_ylim(0, 21)
b.legend(loc='upper left', frameon=False, fontsize=6.4, handlelength=1.6, labelspacing=0.35, borderaxespad=0.0)
b.text(-0.24, 1.04, '(b)', transform=b.transAxes, fontsize=8, ha='left', va='bottom')
assert_clean(fig, 'fig2'); fig.savefig(f'{F}/fig_results.pdf', bbox_inches='tight'); fig.savefig(f'{F}/fig_results.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------- Fig 3: episodes
Z = np.load(f'{R}/s1_preds.npz'); B = np.load(f'{R}/s2_h4_bounds.npz'); S, T = 100, 8832
now, y4, p4, mk = Z['test_speed'], Z['test_y4'], Z['test_p4'], Z['mask4']; prcp = Z['test_prcp']; wk = Z['test_wn_4']; sn = Z['test_sn_4']
cov = lambda k: (y4 >= B[f'{k}_lo']) & (y4 <= B[f'{k}_hi'])
onset = mk & (now >= 45) & (y4 < 45)
ts = Z['test_ts']; tidx = np.tile(np.arange(T), S)
inner = (tidx >= 16) & (tidx < T - 16)
cases = [('Caught by CQR only', onset & cov('CQR') & ~cov('Mondrian-4') & inner & (p4 < 50)),
         ('Missed by all methods', onset & ~cov('CQR') & ~cov('Mondrian-4') & ~cov('Marginal') & inner & (p4 >= 50) & (wk >= 45)),
         ('Rain, missed by Mondrian', onset & ~cov('Mondrian-4') & inner & (prcp > 0))]
fig, axs = plt.subplots(1, 3, figsize=(6.2, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12)); info = []
for ax, (nm, sel), tag in zip(axs, cases, 'abc'):
    ids = np.where(sel)[0]; i = ids[len(ids) // 2]; info.append((tag, nm, int(len(ids)), int(i // T), int(i % T), str(pd.Timestamp('2024-10-01') + pd.Timedelta(minutes=15 * int(i % T)))))
    s0 = i - i % T; lo = i - 12; hi = i + 8; xs = np.arange(lo, hi + 1) - i
    ax.plot(xs, now[lo:hi + 1], color=NAVY, lw=1.0, zorder=3)
    ax.axhline(45, color=ROSED, lw=0.8, ls=(0, (3, 2)))
    for k, (key, col, off) in enumerate([('Mondrian-4', MINTD, -0.35), ('CQR', SKYD, 0.35)]):
        ax.plot([4 + off, 4 + off], [B[f'{key}_lo'][i], B[f'{key}_hi'][i]], color=col, lw=3.2, solid_capstyle='butt', zorder=2)
    ax.scatter([0], [now[i]], s=14, color=NAVY, zorder=4); ax.scatter([4], [y4[i]], s=18, color=TERRA, zorder=5)
    ax.scatter([4], [p4[i]], s=16, marker='D', facecolor='white', edgecolor=NAVY, zorder=5)
    ax.set_xlabel('15-min steps from forecast time', fontsize=6.8); ax.tick_params(labelsize=6.6); despine(ax); ax.set_xlim(-12, 8)
    ax.text(0.0, 1.03, f'({tag}) {nm}', transform=ax.transAxes, fontsize=6.4, ha='left', va='bottom')
axs[0].set_ylabel('Speed (mph)', fontsize=7)
axs[0].legend(handles=[Line2D([], [], color=MINTD, lw=3, label='Mondrian-4'), Line2D([], [], color=SKYD, lw=3, label='CQR'),
                       Line2D([], [], marker='o', ls='', color=TERRA, ms=4, label='Outcome'), Line2D([], [], marker='D', ls='', mfc='white', mec=NAVY, ms=4, label='Point forecast')],
              loc='lower left', frameon=False, fontsize=6, ncol=1, handlelength=1.3, labelspacing=0.3, borderaxespad=0.2)
assert_clean(fig, 'fig3'); fig.savefig(f'{F}/fig_episodes.pdf', bbox_inches='tight'); fig.savefig(f'{F}/fig_episodes.png', dpi=200, bbox_inches='tight')
pd.DataFrame(info, columns=['panel', 'case', 'n_candidates', 'station_index', 'step', 'timestamp']).to_csv(f'{R}/s4_episode_selection.csv', index=False); print(info)
