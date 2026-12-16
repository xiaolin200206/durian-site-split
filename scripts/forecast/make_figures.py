"""Figures 1-5 and supplementary fig. S2 of the manuscript.

Run from the repository root:
    python scripts/forecast/make_figures.py manuscript/figures

Reads only released result files (results_applied/summary_numbers.json, results_applied/forecast/*.csv,
results_clean/summary_main.csv, results_applied/table3_budget_grid.csv, results_applied/table6_calibration.csv).
No training, images or weights are needed. Every value drawn is read from those files; the only
hand-entered values are the visit, pre-registration and lock dates of the timeline (panel 1B),
which are taken from prospective/site_facts.json and the commit history and are asserted below.
"""
import csv, json, os, sys, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

G = Path(__file__).resolve().parents[2]
OUT = sys.argv[1] if len(sys.argv) > 1 else str(G / 'manuscript' / 'figures')
os.makedirs(OUT, exist_ok=True)
N = json.load(open(G / 'results_applied/summary_numbers.json'))
FC = G / 'results_applied/forecast'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'pdf.fonttype': 42})
BLUE, ORANGE, AQUA, YELLOW, GREY, PURPLE = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#8c8c8c', '#8e5bd1'
INK, MUTED, GRID, BAND = '#222222', '#6b6b6b', '#d9d9d9', '#cde2fb'
MM = 1 / 25.4


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT}/{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plabel(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', ha='right', va='bottom')


E = N['external']
RS = N['durian_random']['yolo11n']                      # 0.428, random split of the primary detector (YOLO11n)
LOFO = N['durian_lofo']['yolo11n']                       # 0.223, mean over held-out farms
# P1 threshold as locked: midpoint of the rounded figures 0.223 and 0.428, read from a lock file
P1 = float(json.load(open(G / 'prospective/johor_lock.json'))['predictions']['P1_threshold'])
assert abs(P1 - (round(LOFO, 3) + round(RS, 3)) / 2) < 1e-9, P1
NEW = [('Seremban', 'seremban'), ('Bentong', 'pahang'), ('Penang', 'penang'), ('Tangkak', 'johor'), ('Labis', 'labis')]

# ============ Figure 1: design, timeline and the two forecasts at new sites ============
fig = plt.figure(figsize=(183 * MM, 150 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.05], height_ratios=[0.95, 1.0], hspace=0.42, wspace=0.28)

ax = fig.add_subplot(gs[0, 0]); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10); plabel(ax, 'A', 0.02, 0.98)
boxes = [(8.6, '1  Leave-one-site-out evaluation',
          'each site held out of training, early\nstopping and checkpoint selection', BAND),
         (5.6, '2  Fix two forecasts for a new site',
          'random-split figure (usually reported) and\nrange of K held-out-site scores, level (K-1)/(K+1)', '#b7d4f8'),
         (2.6, '3  Lock, then score once',
          'model hashes, test fingerprint and predictions\ncommitted first; a failed forecast stays visible', '#9ec5f4')]
for y, t, s, c in boxes:
    ax.add_patch(FancyBboxPatch((0.2, y - 1.15), 9.6, 2.3, boxstyle='round,pad=0.02,rounding_size=0.25', fc=c, ec='none'))
    ax.text(0.6, y + 0.5, t, fontsize=7.3, fontweight='bold', va='center', color=INK)
    ax.text(0.6, y - 0.4, s, fontsize=5.9, va='center', color=INK, linespacing=1.25)
for y0, y1 in [(7.4, 6.8), (4.4, 3.8)]:
    ax.annotate('', xy=(5, y1), xytext=(5, y0), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.8))
ax.text(0.2, 0.45, 'Tested on 5 durian farms photographed after the lock\nand 10 publisher-designated camera-trap locations',
        fontsize=5.9, color=MUTED, va='center', linespacing=1.3)

ax2 = fig.add_subplot(gs[0, 1]); plabel(ax2, 'B', -0.42, 1.02)
D = lambda s: dt.date.fromisoformat(s)
facts = json.load(open(G / 'prospective/site_facts.json'))
rows = [('Seremban (NS)', None, '2026-10-11', '2026-10-15'),
        ('Bentong (Pahang)', '2026-10-27', '2026-10-30', '2026-11-02'),
        ('Penang', '2026-10-27', '2026-11-06', '2026-11-08'),
        ('Tangkak (Johor)', '2026-10-27', '2026-11-19', '2026-11-20'),
        ('Labis (Johor)', '2026-10-27', '2026-11-27', '2026-11-28'),
        ('CCT-20 (10 new loc.)', '2026-11-09', None, '2026-11-09')]
for (lab, key), r in zip(NEW, rows[:5]):              # visit dates must match the recorded facts
    v = facts.get(key, {}).get('visited') if isinstance(facts.get(key), dict) else None
    if v: assert v == r[2], (key, v, r[2])
for i, (n, pre, vis, score) in enumerate(rows):
    y = len(rows) - 1 - i
    pts = [d for d in (pre, vis, score) if d]
    ax2.plot([D(min(pts)), D(max(pts))], [y, y], color=GRID, lw=2, zorder=1)
    if pre: ax2.scatter(D(pre), y, marker='s', s=20, color=BLUE, zorder=3)
    if vis: ax2.scatter(D(vis), y, marker='o', s=20, color=AQUA, zorder=3)
    ax2.scatter(D(score), y, marker='D', s=18, color=ORANGE, zorder=4)
    ax2.text(D('2026-10-08'), y, n, ha='right', va='center', fontsize=6.2)
ax2.set_yticks([]); ax2.spines['left'].set_visible(False); ax2.set_xlim(D('2026-10-08'), D('2026-12-02'))
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2)); ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax2.set_ylim(-0.7, len(rows) - 0.3)
ax2.legend([Line2D([], [], color=BLUE, marker='s', ls='', ms=4), Line2D([], [], color=AQUA, marker='o', ls='', ms=4),
            Line2D([], [], color=ORANGE, marker='D', ls='', ms=4)],
           ['pre-registration public', 'site visited', 'locked, then scored once'],
           loc='upper center', bbox_to_anchor=(0.35, -0.12), ncol=3, frameon=False, handletextpad=0.3, columnspacing=0.9, fontsize=5.8)
ax2.set_title('Timeline of the confirmatory tests (2026)', loc='left', fontsize=6.8)

ax = fig.add_subplot(gs[1, 0]); plabel(ax, 'C')
fv = sorted(N['durian_farm_yolo11n'].values()); lo, hi = min(fv), max(fv)
ax.axhspan(lo, hi, color=BAND, zorder=0, lw=0)
ax.scatter([0] * len(fv), fv, s=13, color=BLUE, zorder=3)
ax.axhline(RS, color=MUTED, ls='--', lw=0.9)
ax.text(7.25, RS + 0.009, f'random split {RS:.3f}', ha='right', fontsize=5.9, color=MUTED)
ax.axhline(P1, color=INK, ls=':', lw=0.8)
ax.text(0.75, P1 + 0.008, f'locked threshold P1 = {P1:.4f}', ha='left', fontsize=5.5, color=INK)
ax.text(7.25, lo + 0.008, f'held-out-farm range {lo:.3f}-{hi:.3f}', ha='right', fontsize=5.6, color=BLUE)
STATE = {'Seremban': 'NS', 'Bentong': 'Pahang', 'Penang': 'Penang', 'Tangkak': 'Johor', 'Labis': 'Johor'}
pts = [(f'{a} ({STATE[a]})' if a != 'Penang' else 'Penang', N['prospective'][k]['primary_mean'], '*', ORANGE) for a, k in NEW] + \
      [('Sabah O1', N['sabah']['yolo11n:o1'], 'D', AQUA), ('Sabah O2', N['sabah']['yolo11n:o2'], 'D', AQUA)]
xs = [1.3, 2.25, 3.2, 4.15, 5.1, 6.05, 6.85]
for x, (n, v, mk, c) in zip(xs, pts):
    ax.scatter(x, v, marker=mk, s=70 if mk == '*' else 22, color=c, zorder=4, edgecolor='white', lw=0.5)
    ax.text(x, v - 0.04 if n.startswith('Seremban') else v + 0.018, f'{v:.3f}', ha='center', fontsize=5.6)
ax.set_xticks([0] + xs); ax.set_xticklabels(['8 held-out farms'] + [p[0] for p in pts], fontsize=5.3, rotation=30, ha='right', rotation_mode='anchor')
ax.set_ylabel('mAP50 (YOLO11n)'); ax.set_ylim(0, 0.5); ax.set_xlim(-0.5, 7.3); ax.axvline(0.62, color=GRID, lw=0.6)
F = N['forecast']['durian']
assert F['inside'] == 7 and F['below_random'] == 7
below_c = sum(v < lo for _, v, _, _ in pts); above_rs = sum(v < RS for _, v, _, _ in pts)
assert below_c == 0 and above_rs == 7
ax.set_title('Durian: 7 of 7 new sites inside the range (nominal 78%)', loc='left', fontsize=6.6)
ax.text(0.98, 0.03, 'random split above all 7 sites\nnone below the lower end of the range', transform=ax.transAxes,
        ha='right', va='bottom', fontsize=6.0, fontweight='bold', color=INK)
ax.legend([Line2D([], [], color=ORANGE, marker='*', ls='', ms=7), Line2D([], [], color=AQUA, marker='D', ls='', ms=4)],
          ['farm photographed after the lock', 'Sabah orchard (not locked)'], loc='upper left', frameon=False, fontsize=5.5,
          bbox_to_anchor=(0.08, 1.0))

ax = fig.add_subplot(gs[1, 1]); plabel(ax, 'D')
c = E['cct']['yolo11n']; lv = sorted(c['loso'].values()); lo, hi = min(lv), max(lv)
ax.axhspan(lo, hi, color=BAND, zorder=0, lw=0); ax.scatter([0] * len(lv), lv, s=13, color=BLUE, zorder=3)
ax.axhline(c['random'], color=MUTED, ls='--', lw=0.9)
ax.text(0.9, c['random'] + 0.01, f"random split {c['random']:.3f}", ha='left', fontsize=5.9, color=MUTED)
fr = sorted(c['frozen'].items(), key=lambda x: x[1])
for i, (g, v) in enumerate(fr):
    inside = lo <= v <= hi
    ax.scatter(i + 1.5, v, marker='*', s=60, color=ORANGE if inside else 'white', edgecolor=ORANGE, lw=0.8, zorder=4)
ax.set_xticks([0] + [i + 1.5 for i in range(10)])
ax.set_xticklabels(['10 held-out\nlocations'] + [g.replace('loc', '') for g, _ in fr], fontsize=5.3)
ax.set_xlabel('new camera location (ID)', fontsize=6.2); ax.axvline(0.75, color=GRID, lw=0.6)
assert sum(v < lo for v in c['frozen'].values()) == 0
ax.set_ylim(0.45, 1.0); ax.text(11.0, 0.47, 'open stars: outside the range (both above)\nnone below the lower end', ha='right', fontsize=5.8, fontweight='bold', color=INK)
ax.set_xlim(-0.5, 11.1); ax.set_ylabel('mAP50 (YOLO11n)')
assert c['E3_inside'] == 8
ax.set_title(f"CCT-20 (preregistered, blinded): {c['E3_inside']} of 10 inside (nominal 82%)", loc='left', fontsize=6.6)
save(fig, 'Fig1')

# ============ Figure 2: error of the two point forecasts at each new site ============
R = pd.read_csv(FC / 'intervals_all.csv'); S2 = pd.read_csv(FC / 'point_summary.csv')
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axs[0]; plabel(ax, 'A')
p = R[(R.test == 'new_site') & (R.dataset == 'durian') & (R.model == 'yolo11n')]
order = ['Seremban', 'Bentong', 'Penang', 'Tangkak', 'Labis', 'Sabah O1', 'Sabah O2']
for j, (m, col, lab) in enumerate([('point:random_split', GREY, 'random split'), ('point:loso_mean', BLUE, 'held-out-site mean')]):
    q = p[p.method == m].set_index('unit').loc[order]
    ax.bar(np.arange(7) + (j - 0.5) * 0.36, q['err'], width=0.34, color=col, label=lab)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(7)); ax.set_xticklabels([o.replace(' ', '\n') for o in order], fontsize=5.8)
ax.set_ylabel('forecast minus observed mAP50'); ax.legend(frameon=False, loc='upper right')
ax.set_title('Durian, YOLO11n: error at each new site', loc='left', fontsize=6.8)
ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
ax = axs[1]; plabel(ax, 'B')
groups = [('new_site', 'durian', 'Durian\nnew'), ('new_site', 'cct', 'CCT-20\nnew')] + \
         [('nested_loo', d, {'durian': 'Durian', 'cct': 'CCT-20', 'rdd': 'RDD', 'gwhd': 'GWHD', 'breakhis': 'BreaKHis', 'har': 'HAR'}[d] + '\nLOO')
          for d in ['durian', 'cct', 'rdd', 'gwhd', 'breakhis', 'har']]
PM = {'point:random_split': (GREY, 'random split'), 'point:loso_mean': (BLUE, 'held-out-site mean'), 'point:loso_median': (AQUA, 'held-out-site median')}
for i, (t, d, lab) in enumerate(groups):
    for j, (m, (col, l)) in enumerate(PM.items()):
        q = S2[(S2.test == t) & (S2.dataset == d) & (S2.method == m)]
        if len(q): ax.bar(i + (j - 1) * 0.26, q.mae.iloc[0], width=0.25, color=col, label=l if i == 0 else None)
ax.axvline(1.5, color=GRID, lw=0.8)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[2] for g in groups], fontsize=5.6)
ax.set_ylabel('mean absolute error'); ax.legend(frameon=False, loc='upper right', fontsize=5.6)
ax.set_title('All models: new sites (left) and leave-one-unit-out check', loc='left', fontsize=6.8)
ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
fig.tight_layout(w_pad=2); save(fig, 'Fig2')

# ============ Figure 3: random split versus held-out unit, six datasets ============
main = list(csv.DictReader(open(G / 'results_clean/summary_main.csv', encoding='utf-8-sig')))
panels = [('Durian orchards\nheld-out farm, mAP50', [(r['model'], float(r['item']), float(r['unit_level'])) for r in main if r['dataset'] == 'durian' and r['unit'] == 'farm']),
          ('CCT-20 camera traps*\nheld-out location, mAP50', [(d, E['cct'][d]['random'], E['cct'][d]['loso_mean']) for d in ['yolo11n', 'yolo11s', 'rtdetr-l']]),
          ('RDD2022 road damage*\nheld-out country, mAP50', [(d, E['rdd'][d]['random'], E['rdd'][d]['loso_mean']) for d in ['yolo11n', 'yolo11s', 'rtdetr-l']]),
          ('GWHD 2021 wheat\nheld-out session, mAP50', [(r['model'], float(r['item']), float(r['unit_level'])) for r in main if r['dataset'] == 'gwhd']),
          ('BreaKHis histopathology\nheld-out patient, accuracy', [(r['model'], float(r['item']), float(r['unit_level'])) for r in main if r['dataset'] == 'breakhis']),
          ('UCI HAR activity\nheld-out subject, macro F1', [(r['model'], float(r['item']), float(r['unit_level'])) for r in main if r['dataset'] == 'har'])]
order = {'yolo11n': 0, 'yolo11s': 1, 'yolo11m': 2, 'yolo11l': 3, 'rtdetr-l': 4, 'frcnn-r50': 5, 'yolo11n-cls': 0, 'yolo11s-cls': 1, 'mlp256': 0, 'rf': 1}
lab = {'yolo11n': 'Y11n', 'yolo11s': 'Y11s', 'yolo11m': 'Y11m', 'yolo11l': 'Y11l', 'rtdetr-l': 'RT-DETR', 'frcnn-r50': 'F-RCNN',
       'yolo11n-cls': 'Y11n', 'yolo11s-cls': 'Y11s', 'mlp256': 'MLP', 'rf': 'RF'}
fig, axs = plt.subplots(2, 3, figsize=(183 * MM, 100 * MM)); axs = axs.ravel()
for k, (ax, (t, data)) in enumerate(zip(axs, panels)):
    data = sorted(data, key=lambda x: order[x[0]])
    for i, (m, r, u) in enumerate(data):
        ax.plot([i, i], [u, r], color=GRID, lw=1.6, zorder=1)
        ax.scatter(i, r, s=18, facecolor='white', edgecolor=MUTED, lw=0.9, zorder=3, label='random split' if i == 0 else None)
        ax.scatter(i, u, s=18, color=BLUE, zorder=3, label='held-out unit (mean)' if i == 0 else None)
    ov = [100 * (r - u) / r for _, r, u in data]
    ax.set_xticks(range(len(data))); ax.set_xticklabels([lab[m] for m, _, _ in data], rotation=0 if len(data) < 6 else 30)
    ax.set_title(t, fontsize=6.8, loc='left'); ax.set_xlim(-0.6, len(data) - 0.4); plabel(ax, 'ABCDEF'[k])
    lo = min(u for _, _, u in data); hi = max(r for _, r, _ in data); pad = (hi - lo) * 0.25 + 0.01
    ax.set_ylim(max(0, lo - pad), min(1.0, hi + pad))
    ax.text(0.03, 0.02, f'lower by\n{min(ov):.0f}–{max(ov):.0f}%', transform=ax.transAxes, fontsize=6, color=INK, va='bottom')
    ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(h_pad=2, rect=(0, 0, 1, 0.95)); fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
save(fig, 'Fig3')

# ============ Figure 4: variance decomposition ============
dec = N['decomp']
def f(x):
    try: return float(x)
    except Exception: return 0.0
rows = [('Durian (8 farms × 5 detectors × 5 seeds)', f(dec['durian']['unit']), f(dec['durian']['model']), f(dec['durian']['interaction']), f(dec['durian']['seed']) + f(dec['durian']['residual'])),
        ('CCT-20* (10 locations × 3 detectors)', E['cct']['E2_all']['site'], E['cct']['E2_all']['model'], 0, E['cct']['E2_all']['residual']),
        ('   without RT-DETR-L (exploratory)', E['cct']['E2_yolo_only']['site'], E['cct']['E2_yolo_only']['model'], 0, E['cct']['E2_yolo_only']['residual']),
        ('RDD2022* (7 countries × 3 detectors)', E['rdd']['E2_all']['site'], E['rdd']['E2_all']['model'], 0, E['rdd']['E2_all']['residual']),
        ('GWHD 2021 (47 sessions × 2 detectors)', f(dec['gwhd']['unit']), f(dec['gwhd']['model']), 0, f(dec['gwhd']['seed']) + f(dec['gwhd']['fold']) + f(dec['gwhd']['residual'])),
        ('BreaKHis (81 patients × 2 classifiers)', f(dec['breakhis']['unit']), f(dec['breakhis']['model']), 0, f(dec['breakhis']['seed']) + f(dec['breakhis']['fold']) + f(dec['breakhis']['residual'])),
        ('UCI HAR (30 subjects × 2 classifiers)', f(dec['har']['unit']), f(dec['har']['model']), 0, f(dec['har']['seed']) + f(dec['har']['fold']) + f(dec['har']['residual']))]
fig, ax = plt.subplots(figsize=(120 * MM, 52 * MM))
cols = [BLUE, ORANGE, YELLOW, '#c8c8c8']; names = ['held-out unit', 'model', 'unit × model', 'seed, fold and residual']
for i, (n, *v) in enumerate(rows):
    y = len(rows) - 1 - i; x = 0
    for val, col in zip(v, cols):
        if val > 0: ax.barh(y, val, left=x, color=col, height=0.62, edgecolor='white', lw=1)
        x += val
    ax.text(101, y, f'{v[0]:.0f} / {v[1]:.1f}', va='center', fontsize=6.3)
    ax.text(-1.5, y, n, ha='right', va='center', fontsize=6.3, style='italic' if n.startswith('   ') else 'normal')
ax.text(101, len(rows) - 0.35, 'unit / model (%)', fontsize=6.3, color=MUTED)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlim(0, 100); ax.set_xlabel('Share of variance in per-unit score (%)')
ax.legend([Patch(color=col) for col in cols], names, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=4, frameon=False, handlelength=1)
save(fig, 'Fig4')

# ============ Figure 5: the range against formal intervals ============
S1 = pd.read_csv(FC / 'intervals_summary.csv'); ST = pd.read_csv(FC / 'intervals_stability.csv')
DS = ['durian', 'cct', 'rdd', 'gwhd', 'breakhis', 'har']
DN = {'durian': 'Durian\n(8 farms)', 'cct': 'CCT-20\n(10 loc.)', 'rdd': 'RDD2022\n(7 groups)', 'gwhd': 'GWHD\n(47 sess.)', 'breakhis': 'BreaKHis\n(81 pat.)', 'har': 'UCI HAR\n(30 subj.)'}
MC = {'range': (BLUE, 'o', 'range (min–max)'), 'normal': (ORANGE, 's', 'normal-theory interval'), 'logit': (YELLOW, '^', 'logit-normal interval'),
      'random_effects': (AQUA, 'D', 'random-effects interval'), 'percentile': (GREY, 'v', 'percentile (bootstrap) interval'),
      'tolerance': (PURPLE, 'P', 'normal tolerance interval')}
ORD = list(MC)
fig = plt.figure(figsize=(183 * MM, 125 * MM)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], hspace=0.55, wspace=0.25)
ax = fig.add_subplot(gs[0, 0]); plabel(ax, 'A')
w = S1[S1.test == 'new_site']
for i, d in enumerate(['durian', 'cct']):
    r = w[w.dataset == d]; nom = r.nominal.iloc[0]
    ax.plot([i - 0.32, i + 0.32], [nom, nom], color=INK, lw=1.0)
    for j, m in enumerate(ORD):
        q = r[r.method == m]
        if len(q):
            col, mk, _ = MC[m]; x = i - 0.3 + j * 0.12
            ax.scatter(x, q.coverage.iloc[0], color=col, marker=mk, s=16, zorder=3, edgecolor='white', lw=0.4)
            ax.text(x, q.coverage.iloc[0] + 0.02, f"{q.width.iloc[0]:.2f}", ha='center', fontsize=4.8, color=MUTED, rotation=90, va='bottom')
ax.set_xticks([0, 1]); ax.set_xticklabels(['Durian\n7 sites × 5 det.', 'CCT-20\n10 loc. × 3 det.'], fontsize=6)
ax.set_xlim(-0.6, 1.6); ax.set_ylim(0.55, 1.15); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_ylabel('coverage of new sites'); ax.set_title('Sites never used to build the intervals', loc='left', fontsize=6.8)
ax.text(1.55, 0.57, 'numbers: mean width; black: nominal', ha='right', fontsize=5.0, color=MUTED); ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
ax = fig.add_subplot(gs[0, 1]); plabel(ax, 'B')
n = S1[S1.test == 'nested_loo']
for i, d in enumerate(DS):
    r = n[n.dataset == d]; nom = r.nominal.iloc[0]
    ax.plot([i - 0.32, i + 0.32], [nom, nom], color=INK, lw=1.0, zorder=2)
    for j, m in enumerate(ORD):
        q = r[r.method == m]
        if len(q):
            col, mk, _ = MC[m]
            ax.scatter(i - 0.27 + j * 0.11, q.coverage.iloc[0], color=col, marker=mk, s=16, zorder=3, edgecolor='white', lw=0.4)
ax.set_xticks(range(len(DS))); ax.set_xticklabels([DN[d] for d in DS], fontsize=5.8); ax.set_ylim(0.38, 1.02)
ax.set_ylabel('coverage of the left-out unit'); ax.set_title('Leave-one-unit-out check (range fixed by ranks; shown for reference)', loc='left', fontsize=6.6)
ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
ax.legend([Line2D([], [], color=MC[m][0], marker=MC[m][1], ls='', ms=4) for m in MC], [MC[m][2] for m in MC],
          loc='lower left', frameon=False, ncol=2, handletextpad=0.3, fontsize=5.6)
ax = fig.add_subplot(gs[1, :]); plabel(ax, 'C')
A = ST.groupby(['K', 'method'])[['coverage', 'conf_nominal']].mean().reset_index()
SM = {'conformal': (BLUE, 'o', 'order-statistic interval (by construction)'), 'normal': (ORANGE, 's', 'normal-theory interval'),
      'logit': (YELLOW, '^', 'logit-normal interval'), 'percentile': (GREY, 'v', 'percentile (bootstrap) interval'), 'tolerance': (PURPLE, 'P', 'normal tolerance interval')}
for m, (col, mk, l) in SM.items():
    q = A[A.method == m]; ax.plot(q.K, q.coverage, '-', marker=mk, color=col, ms=4, lw=1.3, label=l)
q = A[A.method == 'conformal']; ax.plot(q.K, q.conf_nominal, ':', color=BLUE, lw=1.0, label='its nominal level')
ax.axhline(0.8, color=INK, ls='--', lw=0.8); ax.text(20.4, 0.805, 'target 0.80', fontsize=6)
ax.set_xticks([5, 8, 10, 15, 20]); ax.set_xlabel('number of held-out units used to build the interval (K)'); ax.set_ylabel('coverage of other units')
ax.set_title('Subsampling GWHD, BreaKHis and UCI HAR units (target 80%; 400 draws each)', loc='left', fontsize=6.8)
ax.legend(frameon=False, ncol=2, loc='lower right', fontsize=5.8); ax.set_xlim(4, 22.5); ax.set_ylim(0.5, 0.95)
ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
save(fig, 'Fig5')

# ============ fig. S2 (supplementary): where to spend the next data budget ============
grid = list(csv.DictReader(open(G / 'results_applied/table3_budget_grid.csv')))
cal = list(csv.DictReader(open(G / 'results_applied/table6_calibration.csv')))
fig, axs = plt.subplots(1, 2, figsize=(150 * MM, 56 * MM))
ax = axs[0]; plabel(ax, 'A')
cmap = {'1': '#9ec5f4', '2': '#5598e7', '4': '#2a78d6', '7': '#104281'}
for k in ['1', '2', '4', '7']:
    r = [x for x in grid if x['k'] == k]; X = [float(x['train_images']) for x in r]; Y = [float(x['unseen_farm_mAP50']) for x in r]
    lo = [float(x['ci_lo']) for x in r]; hi = [float(x['ci_hi']) for x in r]
    ax.plot(X, Y, '-o', color=cmap[k], ms=3.5, lw=1.4, label=f'{k} farm' + ('s' if k != '1' else ''))
    ax.vlines(X, lo, hi, color=cmap[k], lw=0.6)
ax.set_xscale('log'); ax.set_xticks([15, 30, 60, 100, 200, 400, 700]); ax.set_xticklabels(['15', '30', '60', '100', '200', '400', '700'])
ax.minorticks_off(); ax.set_xlabel('training images (15, 50 or all per farm)'); ax.set_ylabel('unseen-farm mAP50 (YOLO11n)')
ax.set_title('Equal-length training (~2,000 iterations), 336 runs', loc='left', fontsize=6.8); ax.legend(frameon=False, loc='upper left')
ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
ax = axs[1]; plabel(ax, 'B')
for arm, col, nm in [('rt', ORANGE, 'add to training, retrain'), ('ft', BLUE, 'fine-tune on them alone')]:
    r = [x for x in cal if x['arm'] == arm]
    Y = [0] + [float(x['gain']) for x in r]; lo = [0] + [float(x['ci_lo']) for x in r]; hi = [0] + [float(x['ci_hi']) for x in r]
    ax.fill_between(range(5), lo, hi, color=col, alpha=0.15, lw=0); ax.plot(range(5), Y, '-o', color=col, ms=3.5, lw=1.4, label=nm)
ax.axhline(0, color=MUTED, lw=0.7); ax.set_xticks(range(5)); ax.set_xticklabels(['0', '5', '10', '20', '~50\n(all)'])
ax.set_xlabel('labelled images from the new farm'); ax.set_ylabel('change in mAP50 (rest of farm)')
ax.set_title("Using a new farm's first labelled images", loc='left', fontsize=6.8); ax.legend(frameon=False, loc='lower right')
ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, 'FigS2')
print('Figures written to', OUT)
