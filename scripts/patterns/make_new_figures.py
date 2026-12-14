import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else 'figs'
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
BLUE, ORANGE, AQUA, YELLOW, GREY = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#8c8c8c'
INK, MUTED, GRID = '#222222', '#6b6b6b', '#d9d9d9'; MM = 1 / 25.4
def plabel(ax, s): ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', ha='right', va='bottom')
def save(fig, name): fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/{name}.png', dpi=300, bbox_inches='tight'); plt.close(fig)

S1 = pd.read_csv('intervals_summary.csv'); S2 = pd.read_csv('point_summary.csv')
DS = ['durian', 'cct', 'rdd', 'gwhd', 'breakhis', 'har']
DN = {'durian': 'Durian\n(8 farms)', 'cct': 'CCT-20\n(10 loc.)', 'rdd': 'RDD2022\n(7 groups)', 'gwhd': 'GWHD\n(47 sess.)', 'breakhis': 'BreaKHis\n(81 pat.)', 'har': 'UCI HAR\n(30 subj.)'}
MC = {'range': (BLUE, 'o', 'range (min–max)'), 'normal': (ORANGE, 's', 'normal-theory interval'), 'logit': (YELLOW, '^', 'logit-normal interval'),
      'random_effects': (AQUA, 'D', 'random-effects interval'), 'percentile': (GREY, 'v', 'percentile (bootstrap) interval'),
      'tolerance': ('#8e5bd1', 'P', 'normal tolerance interval')}
ORD = ['range', 'normal', 'logit', 'random_effects', 'percentile', 'tolerance']

# ---------------- Figure 5: forecasting a new site ----------------
fig = plt.figure(figsize=(183 * MM, 170 * MM)); gs = fig.add_gridspec(3, 2, width_ratios=[0.8, 1.4], height_ratios=[1, 1, 1], hspace=0.75, wspace=0.28)
axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, :])]
ax = axs[0]; plabel(ax, 'A')
n = S1[S1.test == 'nested_loo']
for i, d in enumerate(DS):
    r = n[n.dataset == d]; nom = r.nominal.iloc[0]
    ax.plot([i - 0.32, i + 0.32], [nom, nom], color=INK, lw=1.0, zorder=2)
    for j, m in enumerate(ORD):
        q = r[r.method == m]
        if len(q): c, mk, _ = MC[m]; ax.scatter(i - 0.27 + j * 0.11, q.coverage.iloc[0], color=c, marker=mk, s=16, zorder=3, edgecolor='white', lw=0.4)
ax.set_xticks(range(len(DS))); ax.set_xticklabels([DN[d] for d in DS], fontsize=6); ax.set_ylim(0.38, 1.02); ax.set_xlim(-0.6, len(DS) + 1.9)
ax.set_ylabel('coverage of the held-out unit'); ax.set_title('Leave-one-unit-out check, six datasets (black: nominal; range fixed by ranks)', loc='left', fontsize=6.8)
ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], color=MC[m][0], marker=MC[m][1], ls='', ms=4) for m in MC], [MC[m][2] for m in MC], loc='center right', frameon=False, ncol=1, handletextpad=0.3)

ax = axs[1]; plabel(ax, 'B')
w = S1[S1.test == 'new_site']
xs = {'durian': 0, 'cct': 1}
for d in ['durian', 'cct']:
    r = w[w.dataset == d]; nom = r.nominal.iloc[0]; i = xs[d]
    ax.plot([i - 0.32, i + 0.32], [nom, nom], color=INK, lw=1.0)
    for j, m in enumerate(ORD):
        q = r[r.method == m]
        if len(q):
            c, mk, _ = MC[m]; x = i - 0.3 + j * 0.12
            ax.scatter(x, q.coverage.iloc[0], color=c, marker=mk, s=16, zorder=3, edgecolor='white', lw=0.4)
            ax.text(x, q.coverage.iloc[0] + 0.02, f"{q.width.iloc[0]:.2f}", ha='center', fontsize=4.8, color=MUTED, rotation=90, va='bottom')
ax.set_xticks([0, 1]); ax.set_xticklabels(['Durian\n7 sites × 5 det.', 'CCT-20\n10 loc. × 3 det.'], fontsize=6)
ax.set_xlim(-0.6, 1.6); ax.set_ylim(0.55, 1.15); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_ylabel('coverage of new sites'); ax.set_title('Truly new sites', loc='left', fontsize=6.8)
ax.text(1.55, 0.57, 'numbers: mean width', ha='right', fontsize=5.2, color=MUTED); ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)

ax = axs[2]; plabel(ax, 'C')
groups = [('new_site', 'durian', 'Durian\nnew'), ('new_site', 'cct', 'CCT-20\nnew')] + [('nested_loo', d, {'durian':'Durian','cct':'CCT-20','rdd':'RDD','gwhd':'GWHD','breakhis':'BreaKHis','har':'HAR'}[d]+'\nLOO') for d in DS]
PM = {'point:random_split': (GREY, 'random split'), 'point:loso_mean': (BLUE, 'LOSO mean'), 'point:loso_median': (AQUA, 'LOSO median')}
for i, (t, d, lab) in enumerate(groups):
    for j, (m, (c, l)) in enumerate(PM.items()):
        q = S2[(S2.test == t) & (S2.dataset == d) & (S2.method == m)]
        if len(q): ax.bar(i + (j - 1) * 0.26, q.mae.iloc[0], width=0.24, color=c, label=l if i == 0 else None, edgecolor='white', lw=0.5)
ax.axvline(1.5, color=GRID, lw=0.6)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[2] for g in groups], fontsize=5.4, rotation=0)
ax.set_ylabel('mean absolute error of the forecast'); ax.set_title('Point forecasts of a new unit\'s score', loc='left', fontsize=6.8)
ax.legend(frameon=False, loc='upper left'); ax.grid(axis='y', color=GRID, lw=0.4); ax.set_axisbelow(True)
for lbl in ax.get_xticklabels(): lbl.set_fontsize(5.6)
ax = axs[3]; plabel(ax, 'D')
ST = pd.read_csv('intervals_stability.csv'); A = ST.groupby(['K', 'method'])[['coverage', 'conf_nominal']].mean().reset_index()
SM = {'conformal': 'range', 'normal': 'normal', 'logit': 'logit', 'percentile': 'percentile', 'tolerance': 'tolerance'}
for m, mm in SM.items():
    q = A[A.method == m]; c, mk, l = MC[mm]
    ax.plot(q.K, q.coverage, '-', marker=mk, color=c, ms=4, lw=1.2, label=('order-statistic interval (by construction)' if m == 'conformal' else l))
q = A[A.method == 'conformal']; ax.plot(q.K, q.conf_nominal, ':', color=BLUE, lw=1.0, label='its nominal level')
ax.axhline(0.8, color=INK, lw=0.8, ls='--'); ax.text(20.4, 0.81, 'target 0.80', va='bottom', fontsize=5.6)
ax.set_xticks([5, 8, 10, 15, 20]); ax.set_xlabel('number of held-out units used to build the interval (K)'); ax.set_ylabel('coverage of other units')
ax.set_title('Subsampling GWHD, BreaKHis and UCI HAR units (target 80%; 400 draws each)', loc='left', fontsize=6.8)
ax.set_ylim(0.5, 0.95); ax.set_xlim(4, 23); ax.legend(frameon=False, loc='lower right', ncol=2, fontsize=5.6); ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
save(fig, 'fig5_forecast')

# ---------------- Figure 6: what makes a durian site hard (exploratory) ----------------
T = pd.read_csv('site_difficulty_table.csv')
CL = ['Algal', 'Leaf_rot', 'Phomopsis', 'Psyllid', 'Psyllid_damage', 'leaf_hopper_damage']
CN = ['Algal\nspot', 'Leaf\nrot', 'Phomo-\npsis', 'Psyllid', 'Psyllid\ndamage', 'Leafhopper\ndamage']
order = T.sort_values('score', ascending=False).reset_index(drop=True)
fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 72 * MM), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axs[0]; plabel(ax, 'A')
M = order[[f'AP_{c}' for c in CL]].values.astype(float)
cmap = plt.get_cmap('Blues').copy(); cmap.set_bad('#f2f2f2')
im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=0.7, aspect='auto')
ax.set_xticks(range(6)); ax.set_xticklabels(CN, fontsize=5.6)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{s}  ({v:.2f})" for s, v in zip(order.site, order.score)], fontsize=5.6)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if not np.isnan(M[i, j]): ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=4.6, color='white' if M[i, j] > 0.4 else INK)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.set_label('class AP50 (YOLO11n)', fontsize=6)
ax.set_title('Per-class AP50 by site, sorted by site mAP50 (grey: class absent)', loc='left', fontsize=6.8)
ax = axs[1]; plabel(ax, 'B')
kinds = {'held-out farm': (BLUE, 'o'), 'prospective farm': (ORANGE, '*'), 'Sabah orchard': (AQUA, 'D')}
d = T.dropna(subset=['boxes_per_image'])
for _, r in d.iterrows():
    c, mk = kinds[r.kind]; web = r.capture != 'camera original'
    ax.scatter(r.boxes_per_image, r.score, marker=mk, s=60 if mk == '*' else 18, color='white' if web else c, edgecolor=c, lw=0.9, zorder=3)
    ax.annotate(r.site.replace('Farm ', 'F'), (r.boxes_per_image, r.score), xytext=(3, 2), textcoords='offset points', fontsize=5.2, color=MUTED)
ax.set_xlabel('annotated boxes per image'); ax.set_ylabel('site mAP50 (YOLO11n)')
J = json.load(open('site_difficulty_summary.json'))
rho, p = J['spearman_density']
ax.set_title(f'Denser annotation, lower score (Spearman ρ = {rho:.2f}, n = {len(d)})', loc='left', fontsize=6.8)
h = [Line2D([], [], color=kinds[k][0], marker=kinds[k][1], ls='', ms=5 if kinds[k][1] == '*' else 4) for k in ['held-out farm', 'prospective farm']] + \
    [Line2D([], [], color=ORANGE, marker='*', ls='', ms=5, markerfacecolor='white')]
ax.legend(h, ['held-out farm (camera originals)', 'new farm, camera originals', 'new farm, web client + corrected pre-labels'], frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.24), fontsize=5.8, ncol=1)
ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True); ax.set_ylim(0.05, 0.45)
fig.tight_layout(w_pad=1.5); save(fig, 'fig6_site_difficulty')
print('ok')
