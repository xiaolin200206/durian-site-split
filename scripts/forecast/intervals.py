"""Compare ways of forecasting a model's score at a site absent from training.
Inputs are the released result files of the durian-site-split repository; nothing is retrained.
Run: python intervals.py /path/to/durian-site-split  -> writes intervals_*.csv and prints a summary."""
import sys, json, math
import numpy as np, pandas as pd
from scipy import stats

G = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/gh/github'
OUT = sys.argv[2] if len(sys.argv) > 2 else '.'
rd = lambda p: pd.read_csv(f'{G}/{p}', encoding='utf-8-sig')

# ---------------- per-unit LOSO scores, random-split scores, within-unit seed SE ----------------
units = {}      # (dataset, model) -> pd.Series unit -> score
rand = {}       # (dataset, model) -> random-split score
se = {}         # (dataset, model) -> pd.Series unit -> SE of the unit score over seeds (durian only)
pu = rd('results_clean/summary_per_unit.csv')
for (ds, m), g in pu.groupby(['dataset', 'model']):
    units[(ds, m)] = g.set_index('unit_id')['score'].astype(float)
main = rd('results_clean/summary_main.csv')
for _, r in main.iterrows():
    if r['unit'] in ('farm', 'session', 'patient', 'subject'):
        rand[(r['dataset'], r['model'])] = float(r['item'])
seedrows = pd.concat([rd('results_clean/durian_in_region_clean.csv'), rd('results_clean/durian_in_region_clean_yolo11l.csv'),
                      rd('results_clean/durian_in_region_clean_frcnn.csv')])
seedrows = seedrows[(seedrows.eval_on == 'outer') & (seedrows.checkpoint == 'best') & seedrows.config.str.startswith('byfarm')]
for m, g in seedrows.groupby('model'):
    agg = g.groupby('config')['mAP50'].agg(['mean', 'std', 'count'])
    chk = (agg['mean'] - units[('durian', m)].reindex(agg.index)).abs().max()
    assert chk < 6e-4, (m, chk)          # per-unit file is rounded to 4 dp
    se[('durian', m)] = agg['std'] / np.sqrt(agg['count'])
ext = rd('external_validation/results/all_scores.csv')
for (ds, m), g in ext.groupby(['dataset', 'detector']):
    l = g[g.protocol == 'loso']; units[(ds, m)] = l.set_index('test')['map50'].astype(float)
    rand[(ds, m)] = float(g[g.protocol == 'random']['map50'].iloc[0])

# ---------------- truly new sites ----------------
new = {}        # (dataset, model) -> pd.Series site -> score
FAM = ['yolo11n', 'yolo11s', 'yolo11m', 'yolo11l', 'rtdetr-l']
sites = [('Seremban', 'prospective_per_model.csv'), ('Bentong', 'pahang_per_model.csv'), ('Penang', 'penang_per_model.csv'),
         ('Tangkak', 'johor_per_model.csv'), ('Labis', 'labis_per_model.csv')]
sab = rd('results_applied/extra_eval_clean.csv'); sab = sab[sab.eval_on.str.startswith('sabah_')]
for m in FAM:
    v = {}
    for s, f in sites:
        p = rd(f'prospective/{f}'); p = p[p.family == m]
        v[s] = p.groupby('fold')['mAP50'].mean().mean()
    for o in ('o1', 'o2'):
        q = sab[(sab.model == m) & (sab.eval_on == f'sabah_{o}')]
        v[f'Sabah {o.upper()}'] = q.groupby('config')['mAP50'].mean().mean()
    new[('durian', m)] = pd.Series(v)
for m, g in ext[(ext.dataset == 'cct') & (ext.protocol == 'frozen')].groupby('detector'):
    new[('cct', m)] = g.set_index('test')['map50'].astype(float)
# sanity: reproduce the manuscript's YOLO11n figures
assert abs(new[('durian', 'yolo11n')]['Labis'] - 0.147) < 5e-4 and abs(new[('durian', 'yolo11n')]['Sabah O2'] - 0.315) < 5e-4

# ---------------- interval methods ----------------
def logit(x): x = np.clip(x, 1e-4, 1 - 1e-4); return np.log(x / (1 - x))
def expit(z): return 1 / (1 + np.exp(-np.asarray(z, float)))

def intervals(s, level, s_se=None):
    """s: LOSO scores of K units. Returns dict method -> (lo, hi) at nominal `level`."""
    s = np.asarray(s, float); K = len(s); out = {}
    out['range'] = (s.min(), s.max())                                     # nominal (K-1)/(K+1)
    q = stats.t.ppf((1 + level) / 2, K - 1); m, sd = s.mean(), s.std(ddof=1)
    out['normal'] = (m - q * sd * math.sqrt(1 + 1 / K), m + q * sd * math.sqrt(1 + 1 / K))
    z = logit(s); mz, sz = z.mean(), z.std(ddof=1)
    out['logit'] = tuple(expit([mz - q * sz * math.sqrt(1 + 1 / K), mz + q * sz * math.sqrt(1 + 1 / K)]))
    out['percentile'] = tuple(np.quantile(s, [(1 - level) / 2, (1 + level) / 2]))   # naive percentile (= bootstrap of site scores)
    kf = stats.norm.ppf((1 + level) / 2) * math.sqrt((K - 1) * (1 + 1 / K) / stats.chi2.ppf(0.10, K - 1))   # Howe, 90% confidence
    out['tolerance'] = (m - kf * sd, m + kf * sd)
    if s_se is not None:                                                   # random-effects meta-analysis PI
        v = np.maximum(np.asarray(s_se, float) ** 2, 1e-8); w = 1 / v
        mu_f = (w * s).sum() / w.sum(); Q = (w * (s - mu_f) ** 2).sum()
        tau2 = max(0.0, (Q - (K - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        wr = 1 / (v + tau2); mu = (wr * s).sum() / wr.sum(); se_mu = math.sqrt(1 / wr.sum())
        qr = stats.t.ppf((1 + level) / 2, K - 2); h = qr * math.sqrt(tau2 + se_mu ** 2)
        out['random_effects'] = (mu - h, mu + h)
    return out

def iscore(lo, hi, y, alpha):  # interval score (Gneiting & Raftery 2007); lower is better
    return (hi - lo) + (2 / alpha) * max(0, lo - y) + (2 / alpha) * max(0, y - hi)

rows = []
# A. truly new sites
for key, ys in new.items():
    s = units[key]; K = len(s); level = (K - 1) / (K + 1)
    iv = intervals(s.values, level, se.get(key, pd.Series(dtype=float)).reindex(s.index).values if key in se else None)
    for site, y in ys.items():
        for meth, (lo, hi) in iv.items():
            rows.append(dict(test='new_site', dataset=key[0], model=key[1], unit=site, K=K, level=level, method=meth,
                             lo=lo, hi=hi, y=y, inside=lo <= y <= hi, width=hi - lo, iscore=iscore(lo, hi, y, 1 - level)))
        for pm, val in [('random_split', rand[key]), ('loso_mean', s.mean()), ('loso_median', s.median())]:
            rows.append(dict(test='new_site', dataset=key[0], model=key[1], unit=site, K=K, method='point:' + pm, y=y, pred=val, abs_err=abs(val - y), err=val - y))
# B. leave-one-unit-out within each dataset (all six)
for key, s in units.items():
    if len(s) < 5: continue
    for u in s.index:
        rest = s.drop(u); K = len(rest); level = (K - 1) / (K + 1); y = s[u]
        sse = se[key].reindex(rest.index).values if key in se else None
        for meth, (lo, hi) in intervals(rest.values, level, sse).items():
            rows.append(dict(test='nested_loo', dataset=key[0], model=key[1], unit=u, K=K, level=level, method=meth,
                             lo=lo, hi=hi, y=y, inside=lo <= y <= hi, width=hi - lo, iscore=iscore(lo, hi, y, 1 - level)))
        if key in rand:
            for pm, val in [('random_split', rand[key]), ('loso_mean', rest.mean()), ('loso_median', rest.median())]:
                rows.append(dict(test='nested_loo', dataset=key[0], model=key[1], unit=u, K=K, method='point:' + pm, y=y, pred=val, abs_err=abs(val - y), err=val - y))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/intervals_all.csv', index=False)

iv = R[~R.method.str.startswith('point:')].copy(); iv['inside'] = iv['inside'].astype(bool).astype(float)
S1 = iv.groupby(['test', 'dataset', 'method']).agg(n=('inside', 'size'), coverage=('inside', 'mean'), nominal=('level', 'mean'),
                                                  width=('width', 'mean'), iscore=('iscore', 'mean')).reset_index()
pt = R[R.method.str.startswith('point:')]
S2 = pt.groupby(['test', 'dataset', 'method']).agg(n=('abs_err', 'size'), mae=('abs_err', 'mean'), bias=('err', 'mean')).reset_index()
S1.to_csv(f'{OUT}/intervals_summary.csv', index=False); S2.to_csv(f'{OUT}/point_summary.csv', index=False)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(S1.round(3).to_string()); print(S2.round(3).to_string())
# YOLO-family primary rows for the new-site test
yn = iv[(iv.test == 'new_site') & (iv.model == 'yolo11n')].groupby(['dataset', 'method']).agg(cov=('inside', 'mean'), n=('inside', 'size'), w=('width', 'mean'), isc=('iscore', 'mean'))
print(yn.round(3))
cct_y = iv[(iv.test == 'new_site') & (iv.dataset == 'cct') & (iv.model != 'rtdetr-l')].groupby('method').agg(cov=('inside', 'mean'), n=('inside', 'size'), w=('width', 'mean'), isc=('iscore', 'mean'))
print('CCT YOLO only\n', cct_y.round(3))

cal = S1[S1.test == 'nested_loo'].assign(dev=lambda d: (d.coverage - d.nominal).abs()).groupby('method').agg(mean_abs_dev=('dev', 'mean'), max_abs_dev=('dev', 'max'), datasets=('dev', 'size'))
print('calibration across datasets (nested LOO)\n', cal.round(3))
cal.to_csv(f'{OUT}/calibration_summary.csv')
