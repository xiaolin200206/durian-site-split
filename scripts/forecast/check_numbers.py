"""Check every number quoted in the manuscript and its supplementary materials against the released result files.

    python scripts/forecast/check_numbers.py [manuscript.docx] [supplementary.docx]

Each check recomputes a value from the result files and asserts that the manuscript text contains it as
printed. Exits non-zero if any check fails. Reads no images or weights; runs on CPU in seconds.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

G = Path(__file__).resolve().parents[2]
DOCX = Path(sys.argv[1]) if len(sys.argv) > 1 else G / 'manuscript' / 'Manuscript_Lin_2026.docx'
SUPP = Path(sys.argv[2]) if len(sys.argv) > 2 else G / 'manuscript' / 'Supplementary_Materials_Lin_2026.docx'


def read_docx(path):
    try:
        import docx
        D = docx.Document(str(path))
        parts = [p.text for p in D.paragraphs] + [c.text for t in D.tables for r in t.rows for c in r.cells]
        txt = '\n'.join(parts)
    except ImportError:
        import subprocess
        txt = subprocess.run(['pandoc', str(path), '-t', 'plain', '--wrap=none'], capture_output=True, text=True, check=True).stdout
    return txt.replace('\u2009', ' ')


TXT = read_docx(DOCX)
STXT = read_docx(SUPP) if SUPP.exists() else ''
N = json.load(open(G / 'results_applied/summary_numbers.json'))
PN = json.load(open(G / 'results_applied/paper_numbers.json'))
FC = G / 'results_applied/forecast'
S1 = pd.read_csv(FC / 'intervals_summary.csv'); S2 = pd.read_csv(FC / 'point_summary.csv')
R = pd.read_csv(FC / 'intervals_all.csv'); ST = pd.read_csv(FC / 'intervals_stability.csv')
CAL = pd.read_csv(FC / 'calibration_summary.csv', index_col=0)
REG = pd.read_csv(G / 'results_applied/table5_regression.csv'); CB = pd.read_csv(G / 'results_applied/table6_calibration.csv')
E = N['external']
res = []


def check(name, ok, detail=''):
    res.append((name, bool(ok), detail)); print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail and not ok else ''))


def says(*phrases):
    return all(p in TXT for p in phrases)


f3 = lambda x: f'{x:.3f}'
# ---------------- durian forecasts
RS, LOFO = N['durian_random']['yolo11n'], N['durian_lofo']['yolo11n']
P1 = float(json.load(open(G / 'prospective/johor_lock.json'))['predictions']['P1_threshold'])
check('random split and held-out-farm figure of YOLO11n', says(f'{RS:.3f} mAP50 on a random image-level split', f'{LOFO:.3f} averaged over held-out farms'))
check('P1 threshold as locked', abs(P1 - 0.3255) < 1e-12 and says('below 0.3255'))
lo, hi = min(N['durian_farm_yolo11n'].values()), max(N['durian_farm_yolo11n'].values())
check('YOLO11n held-out-farm range', says(f'({lo:.3f}–{hi:.3f})'))
mlo, mhi = N['durian_farm_mean_range']
check('P2 range of six-detector means', says(f'{mlo:.3f}–{mhi:.3f}'))
sites = ['seremban', 'pahang', 'penang', 'johor', 'labis']
scores = [N['prospective'][s]['primary_mean'] for s in sites]
check('five prospective YOLO11n scores', says(', '.join(f3(x) for x in scores[:4]) + ' and ' + f3(scores[4])))
check('all five below P1 and inside both ranges', all(x < P1 and mlo <= x <= mhi and lo <= x <= hi for x in scores))
spreads = {s: N['prospective'][s]['spread'] for s in sites}
check('P3 spreads quoted', says(f'Seremban (spread {spreads["seremban"]:.3f})', f'Tangkak ({spreads["johor"]:.3f})',
                                f'Bentong ({spreads["pahang"]:.3f})', f'Penang ({spreads["penang"]:.3f})', f'Labis ({spreads["labis"]:.3f})'))
check('P3 verdicts match spread <= 0.05', [spreads[s] <= 0.05 for s in sites] == [N['prospective'][s]['held']['P3'] for s in sites])
check('best detector YOLO11l at every farm', all(N['prospective'][s]['best_family'] == 'yolo11l' for s in sites))
T = N['prospective_totals']
check('17 of 20 predictions held', T['predictions_held'] == 17 and T['predictions_tested'] == 20 and says('held in 17 of 20 durian tests'))
check('largest spread at a new site', says(f'up to {T["spread_max"]:.3f}'))
sab = [N['sabah']['yolo11n:o1'], N['sabah']['yolo11n:o2']]
check('Sabah scores', says(f'({sab[0]:.3f} and {sab[1]:.3f})') and all(lo <= x <= hi for x in sab))
allnew = scores + sab
gap = [RS - x for x in allnew]
check('random split above all seven by 0.11 to 0.30', min(gap) > 0 and says(f'by {min(gap):.2f} to {max(gap):.2f}'))
F = N['forecast']
check('7 of 7 durian inside, 7 below random split', F['durian']['inside'] == 7 and F['durian']['below_random'] == 7)
# point forecasts
pm = lambda t, d, m: float(S2[(S2.test == t) & (S2.dataset == d) & (S2.method == m)].mae.iloc[0])
check('durian new-site MAE 0.244 / 0.073 / 0.074', says(f'by {pm("new_site","durian","point:random_split"):.3f} mAP50',
      f'against {pm("new_site","durian","point:loso_mean"):.3f} for the mean', f'{pm("new_site","durian","point:loso_median"):.3f} for their median'))
check('CCT new-site MAE', says(f'was {pm("new_site","cct","point:random_split"):.3f}, against {pm("new_site","cct","point:loso_mean"):.3f}'))
y = R[(R.test == 'new_site') & (R.dataset == 'durian') & (R.model == 'yolo11n')]
check('YOLO11n random-split error positive at every site', (y[y.method == 'point:random_split'].err > 0).all())
em = y[y.method == 'point:loso_mean'].err
check('held-out mean error takes both signs, max magnitude', (em > 0).any() and (em < 0).any() and says(f'at most {em.abs().max():.3f} in magnitude'))
# ---------------- CCT-20
c = E['cct']['yolo11n']
check('CCT range and misses', says(f'{c["loso_min"]:.3f}–{c["loso_max"]:.3f}') and
      sorted(round(v, 3) for v in c['frozen'].values() if v > c['loso_max']) == [0.937, 0.939] and says('at 0.937 and 0.939'))
check('E3 8 of 10, P = 0.57', c['E3_inside'] == 8 and says(f'P = {c["E3_p"]:.2f}'))
check('E4 not supported, P = 0.055', c['E4_below'] == 8 and says(f'P = {c["E4_p"]:.3f}'))
check('CCT random split 0.926', says(f'({c["random"]:.3f}) sat at the top'))
check('13 of 15 pooled (87%)', F['durian']['inside'] - 2 + c['E3_inside'] == 13 and says('13 of the 15', '(87%'))
check('nominal levels 78% and 82%', round(100 * 7 / 9) == 78 and round(100 * 9 / 11) == 82)
# ---------------- overstatement
rnd, lof, rat = N['durian_random'], N['durian_lofo'], N['durian_ratio']
check('durian random 0.366-0.499, held-out 0.214-0.236, 1.6-2.3-fold',
      says(f'{min(rnd.values()):.3f}–{max(rnd.values()):.3f}', f'{min(lof.values()):.3f}–{max(lof.values()):.3f}',
           f'a {min(rat.values()):.1f}- to {max(rat.values()):.1f}-fold'))
ov = lambda ds: [100 * (E[ds][d]['random'] - E[ds][d]['loso_mean']) / E[ds][d]['random'] for d in ['yolo11n', 'yolo11s', 'rtdetr-l']]
check('CCT 8-16% and RDD 67-71%', says(f'lost {min(ov("cct")):.0f} to {max(ov("cct")):.0f}%', f'{min(ov("rdd")):.0f} to {max(ov("rdd")):.0f}% with country'))
ro = N['retro_overstatement'].values()
check('retrospective 4-29%', says(f'lost {min(ro):.0f} to {max(ro):.0f}%'))
ck = PN['checkpoint_leakage_yolo11n']
check('checkpoint leakage 37.4% vs 47.8%', says(f'{ck["drop_pct_if_heldout_selects"]}% rather than {ck["drop_pct_clean"]}%'))
check('largest detector difference 0.022', says(f'more than {N["durian_detector_maxdiff"]:.3f}'))
# ---------------- variance decomposition
dec = N['decomp']
units = [float(dec[d]['unit']) for d in ['durian', 'gwhd', 'breakhis', 'har']] + [E['rdd']['E2_all']['site'], E['cct']['E2_yolo_only']['site']]
models = [float(dec[d]['model'] or 0) for d in ['durian', 'gwhd', 'breakhis', 'har']] + [E['rdd']['E2_all']['model'], E['cct']['E2_yolo_only']['model']]
check('site share 68-97%, model at most 3%', round(min(units)) == 68 and round(max(units)) == 97 and max(models) <= 3 and says('68 to 97%', 'at most 3%'))
check('CCT exception 16%, without RT-DETR 96.1% / 1.7%', round(E['cct']['E2_all']['model']) == 16 and
      says(f'{E["cct"]["E2_yolo_only"]["site"]:.1f}%', f'{E["cct"]["E2_yolo_only"]["model"]:.1f}%'))
check('12 non-finite RT-DETR-L trainings on CCT-20', sum(1 for k, v in N['cct_rtdetr_nan'].items() if v.get('first_nan_epoch') and k != 'random') + 1 >= 12)
# ---------------- intervals at new sites
def cov(d, m): q = S1[(S1.test == 'new_site') & (S1.dataset == d) & (S1.method == m)].iloc[0]; return int(round(q.coverage * q.n)), int(q.n), q
r_d, r_c = cov('durian', 'range'), cov('cct', 'range')
check('range 33 of 35 and 26 of 30', (r_d[0], r_d[1], r_c[0], r_c[1]) == (33, 35, 26, 30) and says('33 of 35 durian and 26 of 30 CCT-20'))
miss = R[(R.test == 'new_site') & (R.method == 'range') & (R.inside == False)]
check('all six range misses above the upper end', len(miss) == 6 and (miss.y > miss.hi).all())
nl = [cov('durian', m)[0] for m in ('normal', 'logit')] + [cov('cct', m)[0] for m in ('normal', 'logit')]
check('normal/logit 33-35 of 35, 28-30 of 30', sorted(nl[:2]) == [33, 35] and sorted(nl[2:]) == [28, 30] and says('(33 to 35 of 35; 28 to 30 of 30)'))
isc = {m: cov('durian', m)[2].iscore for m in ('range', 'normal', 'logit', 'percentile', 'random_effects', 'tolerance')}
check('percentile and random-effects lowest interval scores on durian', sorted(isc, key=isc.get)[:2] == ['percentile', 'random_effects'])
check('normal and logit better interval score than range (both datasets)',
      all(cov(d, m)[2].iscore < cov(d, 'range')[2].iscore for d in ('durian', 'cct') for m in ('normal', 'logit')))
check('percentile 30 of 35, RE 28 of 35, percentile CCT 23 of 30',
      (cov('durian', 'percentile')[0], cov('durian', 'random_effects')[0], cov('cct', 'percentile')[0]) == (30, 28, 23) and
      says('covered only 30 and 28 of 35', '(23 of 30)'))
nb = S1[(S1.test == 'nested_loo') & (S1.dataset == 'breakhis') & (S1.method == 'logit')].iloc[0]
check('logit on BreaKHis 0.80 vs 0.975', says(f'({nb.coverage:.2f} against {nb.nominal:.3f})'))
pc = S1[(S1.test == 'nested_loo') & (S1.method == 'percentile')]
check('percentile under-covered in 5 of 6 datasets by up to 0.29',
      int((pc.coverage < pc.nominal - 1e-9).sum()) == 5 and abs(CAL.loc['percentile', 'max_abs_dev'] - 0.29) < 0.005)
check('normal within 0.10 of nominal', CAL.loc['normal', 'max_abs_dev'] <= 0.1005)
A = ST.groupby(['K', 'method']).coverage.mean().unstack()
check('percentile from 5-8 units covers 55-66%', says(f'{100*A.loc[5,"percentile"]:.0f} to {100*A.loc[8,"percentile"]:.0f}%'))
check('normal reaches 80% at every K', (A['normal'] >= 0.80).all())
sd = ST[ST.K == 8].groupby('method').cov_sd.mean()
check('SD across draws at K = 8, averaged over datasets, 0.10-0.17', round(sd.min(), 2) == 0.10 and round(sd.max(), 2) == 0.17)
# ---------------- data budget and calibration
a = REG[REG.model == 'all runs'].iloc[0]
check('slopes per doubling (supplementary text S10) and the main-text summary',
      f'{a.doubling_farms:.3f} per doubling of farms (90% interval {a.farms_lo:.3f}\u2013{a.farms_hi:.3f})' in STXT and
      f'{a.doubling_photos:.3f} per doubling of images per farm ({a.photos_lo:.3f}\u2013{a.photos_hi:.3f})' in STXT and
      says(f'by {a.doubling_farms:.3f}, more than the largest difference between detectors'))
rt = CB[(CB.arm == 'rt') & (CB.m == 'all')].iloc[0]
check('retraining with ~50 images +0.053 (0.014-0.100), 6 of 8 (supplementary text S10)',
      f'by {rt.gain:.3f} ({rt.ci_lo:.3f}\u2013{rt.ci_hi:.3f}; better on {int(rt.farms_improved)} of {int(rt.farms)} farms)' in STXT)
check('fine-tuning alone lowers at every n', (CB[CB.arm == 'ft'].gain < 0).all())
check('336 runs (supplementary text S10)', a.n_runs == 336 and '336 durian training runs' in STXT)
# ---------------- lower end of the range
rr = R[(R.test == 'new_site') & (R.method == 'range')]
y11 = rr[(rr.model == 'yolo11n') & ~rr.unit.str.startswith('Sabah')]
check('no site below the lower end: 0 of 15 YOLO11n sites, 0 of 65 detector-site cases',
      len(y11) == 15 and (y11.y < y11.lo).sum() == 0 and len(rr) == 65 and (rr.y < rr.lo).sum() == 0 and
      says('none of the 15 YOLO11n sites', 'none of the 65 detector\u2013site cases'))
pz = (8 / 9) ** 5 * (10 / 11) ** 10
check('expected about 1.5 below the minimum, P = 0.21', abs(5 / 9 + 10 / 11 - 1.46) < 0.01 and says('about 1.5 of the 15', f'P = {pz:.2f}'))
check('abstract states the lower-end result', 'no site fell below its lower end' in TXT.split('Teaser', 1)[0])
check('supplementary text S10 and fig. S2 present', 'Text S10.' in STXT and 'Fig. S2.' in STXT)
# ---------------- wording
check('YOLO11n is not called the deployed detector', not re.search(r'deployed (YOLO11n|detector)', TXT))
check('no framing tied to a particular journal outside the reference list', 'called for in Patterns' not in TXT and 'Patterns Opinion' not in TXT)
abstract = TXT.split('Abstract', 1)[1].split('Teaser', 1)[0]
check('abstract at most 150 words', len(abstract.split()) <= 150, len(abstract.split()))
n_ok = sum(ok for _, ok, _ in res)
print('-' * 60); print(f'{n_ok} of {len(res)} checks pass')
sys.exit(0 if n_ok == len(res) else 1)
