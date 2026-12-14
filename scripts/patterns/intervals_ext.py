"""Extension: more interval methods, fixed nominal levels, and stability as the number of held-out sites grows.
Inputs: the same released files as intervals.py.  Run: python intervals_ext.py REPO OUTDIR"""
import sys, math, numpy as np, pandas as pd
from scipy import stats
G = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/gh/github'
OUT = sys.argv[2] if len(sys.argv) > 2 else '.'
rd = lambda p: pd.read_csv(f'{G}/{p}', encoding='utf-8-sig')
rng = np.random.default_rng(20261214)

units = {}
pu = rd('results_clean/summary_per_unit.csv')
for (ds, m), g in pu.groupby(['dataset', 'model']): units[(ds, m)] = g['score'].astype(float).values
ext = rd('external_validation/results/all_scores.csv')
for (ds, m), g in ext[ext.protocol == 'loso'].groupby(['dataset', 'detector']): units[(ds, m)] = g['map50'].astype(float).values
new = {}
sites = ['prospective_per_model.csv', 'pahang_per_model.csv', 'penang_per_model.csv', 'johor_per_model.csv', 'labis_per_model.csv']
sab = rd('results_applied/extra_eval_clean.csv'); sab = sab[sab.eval_on.str.startswith('sabah_')]
for m in ['yolo11n', 'yolo11s', 'yolo11m', 'yolo11l', 'rtdetr-l']:
    v = [rd(f'prospective/{f}').query('family == @m').groupby('fold')['mAP50'].mean().mean() for f in sites]
    v += [sab[(sab.model == m) & (sab.eval_on == f'sabah_{o}')].groupby('config')['mAP50'].mean().mean() for o in ('o1', 'o2')]
    new[('durian', m)] = np.array(v)
for m, g in ext[(ext.dataset == 'cct') & (ext.protocol == 'frozen')].groupby('detector'): new[('cct', m)] = g['map50'].astype(float).values

def logit(x): x = np.clip(x, 1e-4, 1 - 1e-4); return np.log(x / (1 - x))
def expit(z): return 1 / (1 + np.exp(-np.asarray(z, float)))
def methods(s, lev):
    s = np.sort(np.asarray(s, float)); K = len(s); out = {}
    # split-conformal / jackknife+ on site scores: order statistics; largest r with 1-2r/(K+1) >= lev (r >= 1)
    r = max(1, int(math.floor((1 - lev) * (K + 1) / 2 + 1e-9)))
    out['conformal'] = (s[r - 1], s[K - r]); out['_conf_nominal'] = 1 - 2 * r / (K + 1)
    q = stats.t.ppf((1 + lev) / 2, K - 1); m, sd = s.mean(), s.std(ddof=1); h = q * sd * math.sqrt(1 + 1 / K)
    out['normal'] = (m - h, m + h)
    z = logit(s); hz = q * z.std(ddof=1) * math.sqrt(1 + 1 / K); out['logit'] = tuple(expit([z.mean() - hz, z.mean() + hz]))
    out['percentile'] = tuple(np.quantile(s, [(1 - lev) / 2, (1 + lev) / 2]))           # naive percentile / bootstrap-style
    kf = stats.norm.ppf((1 + lev) / 2) * math.sqrt((K - 1) * (1 + 1 / K) / stats.chi2.ppf(0.10, K - 1))   # Howe, 90% confidence
    out['tolerance'] = (m - kf * sd, m + kf * sd)
    return out

rows = []
# (1) fixed nominal levels, leave-one-unit-out, every dataset; and new sites
for lev in (0.8, 0.9):
    for key, s in units.items():
        for i in range(len(s)):
            rest = np.delete(s, i); iv = methods(rest, lev)
            for k, (lo, hi) in [(k, v) for k, v in iv.items() if not k.startswith('_')]:
                rows.append(dict(test='nested_loo', level=lev, dataset=key[0], model=key[1], K=len(rest), method=k, inside=lo <= s[i] <= hi, width=hi - lo,
                                 conf_nominal=iv['_conf_nominal']))
    for key, ys in new.items():
        iv = methods(units[key], lev)
        for y in ys:
            for k, (lo, hi) in [(k, v) for k, v in iv.items() if not k.startswith('_')]:
                rows.append(dict(test='new_site', level=lev, dataset=key[0], model=key[1], K=len(units[key]), method=k, inside=lo <= y <= hi,
                                 width=hi - lo, above=y > hi, below=y < lo, conf_nominal=iv['_conf_nominal']))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/intervals_ext_all.csv', index=False)
S = R.groupby(['test', 'level', 'dataset', 'method']).agg(n=('inside', 'size'), coverage=('inside', 'mean'), width=('width', 'mean'),
                                                         conf_nominal=('conf_nominal', 'mean')).reset_index()
S.to_csv(f'{OUT}/intervals_ext_summary.csv', index=False)

# (2) stability: subsample K calibration units from the three large datasets, cover the remaining units
stab = []
for ds in ('gwhd', 'breakhis', 'har'):
    for key in [k for k in units if k[0] == ds]:
        s = units[key]
        for K in (5, 8, 10, 15, 20):
            for rep in range(400):
                idx = rng.permutation(len(s)); cal, test = s[idx[:K]], s[idx[K:]]
                for lev in (0.8,):
                    iv = methods(cal, lev)
                    for k, (lo, hi) in [(k, v) for k, v in iv.items() if not k.startswith('_')]:
                        stab.append((ds, key[1], K, rep, k, ((test >= lo) & (test <= hi)).mean(), hi - lo, iv['_conf_nominal']))
    print('stability done', ds, flush=True)
T = pd.DataFrame(stab, columns=['dataset', 'model', 'K', 'rep', 'method', 'coverage', 'width', 'conf_nominal'])
ST = T.groupby(['dataset', 'K', 'method']).agg(coverage=('coverage', 'mean'), cov_sd=('coverage', 'std'), width=('width', 'mean'),
                                               conf_nominal=('conf_nominal', 'mean'), p10=('coverage', lambda x: np.quantile(x, 0.1))).reset_index()
ST.to_csv(f'{OUT}/intervals_stability.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)
print(S[S.level == 0.8].round(3).to_string()); print(S[(S.level == 0.9)].round(3).to_string())
print(ST.round(3).to_string())
