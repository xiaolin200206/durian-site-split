"""Exploratory: what makes a durian site hard for the deployed detector (YOLO11n)?
Uses only released per-class results; 15 sites = 8 held-out farms + 5 prospective farms + 2 Sabah orchards."""
import sys, numpy as np, pandas as pd
from scipy import stats
G = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/gh/github'
OUT = sys.argv[2] if len(sys.argv) > 2 else '.'
rd = lambda p: pd.read_csv(f'{G}/{p}', encoding='utf-8-sig')
CL = ['Algal', 'Leaf_rot', 'Phomopsis', 'Psyllid', 'Psyllid_damage', 'leaf_hopper_damage']

ap = {}; score = {}; kind = {}
pc = rd('results_applied/per_class_by_farm.csv'); pc = pc[pc.model == 'yolo11n']
pu = rd('results_clean/summary_per_unit.csv'); pu = pu[(pu.dataset == 'durian') & (pu.model == 'yolo11n')]
for f in range(8):
    s = f'Farm {f}'; g = pc[pc.heldout_farm == f]
    ap[s] = {r['class']: r['new_farm_AP50'] for _, r in g.iterrows() if r['images_with_class'] > 0}
    score[s] = float(pu[pu.unit_id == f'byfarm_fold{f}']['score'].iloc[0]); kind[s] = 'held-out farm'
for s, fn in [('Seremban', 'prospective_per_model.csv'), ('Bentong', 'pahang_per_model.csv'), ('Penang', 'penang_per_model.csv'),
              ('Tangkak', 'johor_per_model.csv'), ('Labis', 'labis_per_model.csv')]:
    p = rd(f'prospective/{fn}'); p = p[p.family == 'yolo11n']
    fm = p.reindex(columns=['fold'] + [f'AP50::{c}' for c in CL] + ['mAP50']).groupby('fold').mean()
    ap[s] = {c: fm[f'AP50::{c}'].mean() for c in CL if fm[f'AP50::{c}'].notna().any()}
    score[s] = fm['mAP50'].mean(); kind[s] = 'prospective farm'
sab = rd('results_applied/extra_eval_clean.csv')
for o in ('o1', 'o2'):
    q = sab[(sab.model == 'yolo11n') & (sab.eval_on == f'sabah_{o}')]
    fm = q.reindex(columns=['config'] + [f'AP50::{c}' for c in CL] + ['mAP50']).groupby('config').mean()
    s = f'Sabah {o.upper()}'
    ap[s] = {c: fm[f'AP50::{c}'].mean() for c in CL if fm[f'AP50::{c}'].notna().any()}
    score[s] = fm['mAP50'].mean(); kind[s] = 'Sabah orchard'
# consistency: mAP50 is the mean of the present classes' AP (within rounding of fold/seed averaging order)
for s in ap: assert abs(np.mean(list(ap[s].values())) - score[s]) < 0.02, (s, np.mean(list(ap[s].values())), score[s])

# box density (boxes per image), where recorded
t1 = rd('results_applied/table1_farms.csv')
dens = {f'Farm {int(r.farm)}': r.boxes / r.images for r in t1.itertuples()}
dens.update({'Seremban': 810 / 82, 'Bentong': 3537 / 169, 'Penang': 1229 / 54, 'Tangkak': 940 / 114, 'Labis': 1538 / 81})
capture = {s: ('web client, pre-labelled' if s in ('Bentong', 'Penang', 'Tangkak', 'Labis') else 'camera original') for s in ap}

# (1) additive decomposition of the site x class AP table
long = pd.DataFrame([(s, c, v) for s in ap for c, v in ap[s].items()], columns=['site', 'cls', 'ap'])
def ss_resid(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b; return (r ** 2).sum()
y = long.ap.values; one = np.ones((len(y), 1))
S = pd.get_dummies(long.site, drop_first=True).values.astype(float); C = pd.get_dummies(long.cls, drop_first=True).values.astype(float)
tot = ((y - y.mean()) ** 2).sum(); full = ss_resid(np.hstack([one, S, C]), y)
ss_site = ss_resid(np.hstack([one, C]), y) - full          # site, adjusted for class (type II)
ss_cls = ss_resid(np.hstack([one, S]), y) - full           # class, adjusted for site
dec = {'cells': len(y), 'site_share': ss_site / tot, 'class_share': ss_cls / tot, 'residual_share': full / tot,
       'overlap_share': 1 - (ss_site + ss_cls + full) / tot}

# (2) class-mix forecast: mean over present classes of each class's typical unseen-farm AP from the held-out farms
#     (leaving the site itself out when it is one of them)
rows = []
farms = [f'Farm {f}' for f in range(8)]
for s in ap:
    ref = [f for f in farms if f != s]
    cm = {c: np.mean([ap[f][c] for f in ref if c in ap[f]]) for c in CL}
    pred_mix = np.mean([cm[c] for c in ap[s]])
    pred_mean = np.mean([score[f] for f in ref])
    hard = sum(1 for c in ('Psyllid', 'Psyllid_damage') if c in ap[s])
    rows.append(dict(site=s, kind=kind[s], score=score[s], pred_class_mix=pred_mix, pred_loso_mean=pred_mean,
                     n_classes=len(ap[s]), psyllid_classes=hard, boxes_per_image=dens.get(s), capture=capture[s],
                     **{f'AP_{c}': ap[s].get(c) for c in CL}))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/site_difficulty_table.csv', index=False)
res = {}
res['mae_class_mix'] = (T.score - T.pred_class_mix).abs().mean(); res['mae_loso_mean'] = (T.score - T.pred_loso_mean).abs().mean()
res['spearman_class_mix'] = stats.spearmanr(T.score, T.pred_class_mix)
d = T.dropna(subset=['boxes_per_image']); res['spearman_density'] = stats.spearmanr(d.score, d.boxes_per_image); res['n_density'] = len(d)
res['spearman_nclasses'] = stats.spearmanr(T.score, T.n_classes)
# within-class: does a site that is hard on one class tend to be hard on the others? mean pairwise Spearman of class columns across sites
cols = [f'AP_{c}' for c in CL]; pr = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        z = T[[cols[i], cols[j]]].dropna()
        if len(z) >= 6: pr.append(stats.spearmanr(z.iloc[:, 0], z.iloc[:, 1]).statistic)
res['mean_pairwise_class_spearman'] = (np.mean(pr), len(pr))
# site residual after class adjustment, per capture pipeline
b, *_ = np.linalg.lstsq(np.hstack([one, S, C]), y, rcond=None)
pd.set_option('display.width', 220)
print(T[['site', 'kind', 'score', 'pred_class_mix', 'pred_loso_mean', 'n_classes', 'psyllid_classes', 'boxes_per_image', 'capture']].round(3).to_string())
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in dec.items()})
for k, v in res.items(): print(k, v)
import json
json.dump({'decomposition': dec, **{k: (list(v) if isinstance(v, tuple) else (float(v.statistic), float(v.pvalue)) if hasattr(v, 'pvalue') else v) for k, v in res.items()}},
          open(f'{OUT}/site_difficulty_summary.json', 'w'), indent=1, default=float)
