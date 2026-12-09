"""Shared figure helpers for paper I: pastel palette and overlap check."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
NAVY = '#1F2A44'; TERRA = '#E07A5F'; SKY = '#BFD9F2'; SKYD = '#6FA3D6'; MINT = '#BFE3CF'; MINTD = '#6DB894'
BUTTER = '#F6E3A6'; PEACH = '#F9D5C0'; ROSE = '#F2B5B0'; ROSED = '#E58C8C'; AQUA = '#BCE6E8'
plt.rcParams.update({'font.family': 'Inter', 'text.color': NAVY, 'axes.labelcolor': NAVY, 'xtick.color': NAVY,
                     'ytick.color': NAVY, 'axes.edgecolor': NAVY, 'font.size': 8.5, 'axes.linewidth': 0.7,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
def despine(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)

def assert_clean(fig, name, pad=0.0):
    """No two text artists may overlap; raises with the offending pair."""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    items = [(t.get_text(), t.get_window_extent(r)) for t in fig.texts if t.get_text().strip()]
    for ax in fig.axes:
        pool = ax.texts + ([ax.title] if ax.title.get_text() else [])
        if ax.axison:
            for axis, lim in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
                axis.get_ticklabels()
                for tk, lb in zip(axis.get_major_ticks(), axis.get_ticklabels()):
                    if lim[0] - 1e-9 <= tk.get_loc() <= lim[1] + 1e-9: pool.append(lb)
            pool = pool + [ax.xaxis.label, ax.yaxis.label]
        for t in pool:
            if t.get_text().strip() and t.get_visible():
                items.append((t.get_text(), t.get_window_extent(r)))
        lg = ax.get_legend()
        if lg is not None: items.append(('legend', lg.get_window_extent(r)))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a.x0 < b.x1 - pad and b.x0 < a.x1 - pad and a.y0 < b.y1 - pad and b.y0 < a.y1 - pad:
                raise AssertionError(f'{name}: overlap {items[i][0]!r} / {items[j][0]!r}')
    print(name, 'text overlap check passed', len(items), 'items')
