"""Pipeline figure: three horizontal lanes (data, calibration, operator layer), snake order, orthogonal arrows only."""
import warnings; warnings.filterwarnings('ignore')
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figlib9 import *
plt.rcParams['font.family'] = ['Inter', 'DejaVu Sans']
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
LANE = [('#EEF5FC', '#C9DFF2'), ('#EFF8F3', '#C5E4D2'), ('#FFF9E8', '#F0E0A8')]
STD = ('#FFFFFF', '#9DBFE0'); NEW = ('#FBD9C8', '#E8A98B')
AP = dict(arrowstyle='-|>', color=NAVY, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7)
lanes = [('Data and\nforecasts', 'R', [('PeMS D4 speeds,\n100 stations', 0), ('Features and\ntime-ordered split', 0), ('LightGBM point and\nquantile forecasts', 0), ('Regime labels and\nonset events', 1)]),
         ('Calibration\ndesigns', 'L', [('Marginal, Mondrian,\nCQR, ACI', 0), ('PID tracker and\nconditional groups', 1), ('Transition-aware\nMondrian (TAM)', 1), ('TAM on CQR\nscores', 1)]),
         ('Operator\nlayer', 'R', [('Coverage by regime,\nstation bootstrap', 1), ('Alert cost across\ncost ratios', 1), ('Missed-onset\nepisode coding', 1), ('Joint display of\nnumbers and cases', 1)])]
fig = plt.figure(figsize=(6.0, 3.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
LH, LTOPS = 26.0, [99.0, 70.0, 41.0]; BW, BH, GAP, X0 = 17.0, 13.0, 3.4, 17.5; LBX, LBW = 1.0, 13.0
pos = lambda k: X0 + k * (BW + GAP)           # left edge of column k (0..3)
tops = {}
for li, (name, d, blocks) in enumerate(lanes):
    top = LTOPS[li]; fc, ec = LANE[li]
    ax.add_patch(FancyBboxPatch((LBX, top - LH), 98.0, LH, boxstyle='round,pad=0,rounding_size=1.5', fc=fc, ec=ec, lw=0.8, zorder=1))
    ax.text(LBX + LBW / 2 + 0.5, top - LH / 2, name, fontsize=8.0, ha='center', va='center', zorder=4, linespacing=1.15)
    yb = top - LH / 2 - BH / 2
    cols = range(4) if d == 'R' else range(3, -1, -1)       # right-to-left lane reverses the column order
    prev = None
    for k, col in zip(range(4), cols):
        lab, new = blocks[k]; x = pos(col); f, e = NEW if new else STD
        ax.add_patch(FancyBboxPatch((x, yb), BW, BH, boxstyle='round,pad=0,rounding_size=1.0', fc=f, ec=e, lw=0.8, zorder=3))
        ax.text(x + BW / 2, yb + BH / 2, lab, fontsize=6.4, ha='center', va='center', zorder=4, linespacing=1.2)
        tops[(li, col)] = (yb + BH, yb)
        if prev is not None:
            px = pos(prev)
            if d == 'R': ax.annotate('', xy=(x, yb + BH / 2), xytext=(px + BW, yb + BH / 2), arrowprops=AP, zorder=5)
            else: ax.annotate('', xy=(x + BW, yb + BH / 2), xytext=(px, yb + BH / 2), arrowprops=AP, zorder=5)
        prev = col
# vertical connectors between lanes: lane 1 ends at the right, lane 2 starts at the right and ends at the left
for (a, ca, b, cb) in [(0, 3, 1, 3), (1, 0, 2, 0)]:
    cx = pos(ca) + BW / 2
    ax.annotate('', xy=(cx, tops[(b, cb)][0]), xytext=(cx, tops[(a, ca)][1]), arrowprops=AP, zorder=5)
for k, (kind, txt) in enumerate(zip((STD, NEW), ('Standard step', 'Tested here'))):
    x0 = 36 + k * 22
    ax.add_patch(FancyBboxPatch((x0, 4.0), 4.2, 5.0, boxstyle='round,pad=0,rounding_size=0.8', fc=kind[0], ec=kind[1], lw=0.8))
    ax.text(x0 + 5.6, 6.5, txt, fontsize=7.4, va='center')
assert_clean(fig, 'BA'); fig.savefig(os.path.join(OUT, 'fig_pipeline.pdf')); fig.savefig(os.path.join(OUT, 'fig_pipeline.png'), dpi=200); print('ok')
