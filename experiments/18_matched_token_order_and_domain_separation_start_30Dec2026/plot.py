"""Draw the prespecified contrasts and the paired domain gaps in native distance units."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).parent
mpl.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.right': False, 'axes.spines.left': False,
                     'axes.spines.top': False, 'axes.edgecolor': '#c1cbd4',
                     'xtick.color': '#405065', 'ytick.color': '#213447'})
records = json.loads((ROOT / 'summary.json').read_text())
with (ROOT / 'quartets.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['setting']=='blocks_5']
ink, teal, orange = '#162e47', '#00756d', '#b54920'
fig = plt.figure(figsize=(11.8, 4.25))
fig.text(.025, .92, 'What changes when token order is disrupted?', fontsize=17, weight='bold', color=ink)
fig.text(.025, .855, 'GPT-2 with five adaptation epochs    /    20,480 passages    /    10 groups of four batches', color='#43576c')
ax = fig.add_axes([.25,.205,.33,.515])
ax.set_title('Contrasts in Task2Vec distance', loc='left', fontsize=11, weight='bold', color=ink, pad=13)
labels = ['Order, blocks only', 'Order, all filters', 'Drop in domain gap, blocks', 'Remaining gap, blocks']
ax.set_yticks(range(4), labels)
ax.set_ylim(3.55,-.55)
ax.axvline(0, color='#77889a', linestyle=':', lw=1.3)
ax.grid(axis='x', color='#e1e8ec', lw=.7)
ax.tick_params(axis='both', length=0, pad=8)
ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
for i, r in enumerate(records['primary']):
    lo, hi = r['ci95']
    ax.plot([lo, hi], [i, i], lw=3, color=teal, solid_capstyle='round')
    ax.scatter(r['mean'], i, color=ink, zorder=4, s=16)
    ax.vlines([lo,hi], i-.07, i+.07, color=teal, lw=1.1)
    ax.text(.96 if i < 2 else .10, i+.33, f"{r['mean']:.5f}  [{lo:.5f}, {hi:.5f}]",
            transform=ax.get_yaxis_transform(), ha='right' if i < 2 else 'left',
            va='center', fontsize=8, color='#43576c')
    ax.text(-.69, i, r['id'], transform=ax.get_yaxis_transform(), color=teal, va='center', weight='bold')
ax2 = fig.add_axes([.715,.205,.24,.515])
ax2.set_title('Domain gap, blocks only', loc='left', fontsize=11, weight='bold', color=ink, pad=13)
g = np.array([[float(r['gap_N']), float(r['gap_S'])] for r in rows])
ax2.set_xlim(-.28,1.28)
ax2.set_xticks([0,1],['Original','Shuffled'])
ax2.tick_params(axis='both', length=0, pad=6)
ax2.grid(axis='y', color='#e1e8ec', lw=.7)
ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))
ax2.plot([0,1], g.T, color='#93a7b5', marker='o', ms=3, lw=1.05, alpha=.8)
ax2.plot([0,1], g.mean(axis=0), color=orange, marker='o', ms=6, lw=2.6)
ax2.axhline(0, color='#77889a', linestyle=':', lw=1.1)
fig.text(.025,.045,'Points show means. Bars show marginal 95% bootstrap intervals.', color='#43576c', fontsize=9)
fig.text(.655,.045,'Each gray line is one group. Orange shows the mean.', color='#43576c', fontsize=9)
fig.savefig(ROOT/'matched_order.png',dpi=200)
fig.savefig(ROOT/'matched_order.pdf',metadata={'CreationDate':None,'ModDate':None})
