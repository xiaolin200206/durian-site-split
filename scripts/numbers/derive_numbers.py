"""Run from anywhere: python scripts/numbers/derive_numbers.py. Derive the summary numbers used by the figures and the number check from the released result files."""
import csv, json, glob, statistics as st
from math import comb
from collections import defaultdict
from pathlib import Path
G=str(Path(__file__).resolve().parents[2])  # repository root
EXT={'cct':f'{G}/external_validation','rdd':f'{G}/external_validation'}
N={}
def rd(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
# --- durian main study
main=rd(f'{G}/results_clean/summary_main.csv')
dur={r['model']:r for r in main if r['dataset']=='durian' and r['unit']=='farm'}
N['durian_random']={m:float(r['item']) for m,r in dur.items()}
N['durian_lofo']={m:float(r['unit_level']) for m,r in dur.items()}
N['durian_ratio']={m:N['durian_random'][m]/N['durian_lofo'][m] for m in dur}
pu=rd(f'{G}/results_clean/summary_per_unit.csv')
farm=defaultdict(dict)
for r in pu:
    if r['dataset']=='durian': farm[r['model']][r['unit_id']]=float(r['score'])
N['durian_farm_yolo11n']=farm['yolo11n']
fm={u:st.mean(farm[m][u] for m in farm) for u in farm['yolo11n']}
N['durian_farm_mean_range']=[min(fm.values()),max(fm.values())]
y=farm['yolo11n']; N['durian_yolo11n_range']=[min(y.values()),max(y.values())]
lofo=N['durian_lofo']; N['durian_detector_maxdiff']=max(lofo.values())-min(lofo.values())
dec=rd(f'{G}/results_clean/summary_decomposition.csv')
N['decomp']={r['dataset']:{k:r[k] for k in ['unit','model','interaction','seed','fold','residual']} for r in dec}
N['retro_overstatement']={(r['dataset']+':'+r['model']):float(r['overstatement_pct']) for r in main if r['dataset']!='durian'}
# Sabah YOLO11n per orchard: seeds within fold, then folds
sab=rd(f'{G}/results_applied/extra_eval_clean.csv'); acc=defaultdict(lambda: defaultdict(list))
for r in sab:
    if r['eval_on'].startswith('sabah_'): acc[(r['model'],r['eval_on'][6:])][r['config']].append(float(r['mAP50']))
N['sabah']={f'{m}:{g}':st.mean(st.mean(v) for v in d.values()) for (m,g),d in acc.items()}
# --- prospective: every scored site of the series (Seremban, Bentong, Penang, Tangkak, Labis), computed from its
# lock file and per-model table only, so the test-set images are not needed. The series ends with Labis
# (prospective/README.md, amendment of 2026-12-14). Sites already in prospective_sites_summary.json are checked
# against it, so the two computations cannot drift apart.
PROSP=[('seremban','prospective_lock.json','prospective_per_model.csv'),('pahang','pahang_lock.json','pahang_per_model.csv'),
       ('penang','penang_lock.json','penang_per_model.csv'),('johor','johor_lock.json','johor_per_model.csv'),
       ('labis','labis_lock.json','labis_per_model.csv')]
FAM=['yolo11n','yolo11s','yolo11m','yolo11l','rtdetr-l']
def prosp_site(lock_f,csv_f):
    lock=json.load(open(f'{G}/prospective/{lock_f}',encoding='utf-8')); rows=rd(f'{G}/prospective/{csv_f}')
    cls_names=[k[6:] for k in rows[0] if k.startswith('AP50::')]
    fold_means,per_class={},{}
    for fa in FAM:
        by=defaultdict(list)
        for r in rows:
            if r['family']==fa: by[int(r['fold'])].append(r)
        fold_means[fa]={k:st.mean(float(r['mAP50']) for r in v) for k,v in sorted(by.items())}
        if fa=='yolo11n':
            for c in cls_names:
                k='AP50::'+c; pf=[st.mean(float(r[k]) for r in v if r.get(k) not in (None,'')) for v in by.values() if any(r.get(k) not in (None,'') for r in v)]
                if pf: per_class[c]=st.mean(pf)
    means={fa:st.mean(fold_means[fa].values()) for fa in FAM}
    order=sorted(FAM,key=lambda f:means[f],reverse=True); pc=sorted(per_class.items(),key=lambda kv:kv[1])
    y=fold_means['yolo11n']; pred=lock['predictions']; lo,hi=lock['paper_values']['per_farm_range']
    psy=[c for c in per_class if c in ('Psyllid','Psyllid_damage')]; low2=[c for c,_ in pc[:2]]
    spread=max(means.values())-min(means.values()); p=means['yolo11n']
    held={'P1':p<pred['P1_threshold'],'P2':lo<=p<=hi,'P3':spread<=0.05,'P4':(any(c in low2 for c in psy) if len(psy)==2 else None)}
    return {'primary_mean':p,'spread':spread,'lowest_class':pc[0][0],'second_lowest_class':pc[1][0],
            'best_family':order[0],'worst_family':order[-1],'family_means':means,
            'yolo11n_set_range':[min(y.values()),max(y.values())],'n_images':lock['test_set']['n_images'],
            'held':held,'n_held':sum(1 for v in held.values() if v),'locked':lock['created']}
ps=json.load(open(f'{G}/results_applied/prospective_sites_summary.json',encoding='utf-8'))
N['prospective']={}
for s,lf,cf in PROSP:
    N['prospective'][s]=d=prosp_site(lf,cf)
    if s in ps:   # cross-check against the full summary (which also reads the test-set labels)
        for k in ['primary_mean','spread','lowest_class','second_lowest_class','best_family','worst_family']:
            a,b=d[k],ps[s]['derived'][k]
            assert (abs(a-b)<1e-12 if isinstance(a,float) else a==b),(s,k,a,b)
        assert d['n_images']==ps[s]['test_set']['images'],(s,'n_images')
        assert all(d['held'][k]==ps[s]['predictions'][k]['held'] for k in d['held']),(s,'verdicts')
pv=N['prospective']
N['prospective_totals']={'sites':len(pv),'images':sum(v['n_images'] for v in pv.values()),
    'predictions_held':sum(v['n_held'] for v in pv.values()),'predictions_tested':sum(1 for v in pv.values() for x in v['held'].values() if x is not None),
    'p3_failed':[s for s,v in pv.items() if v['held']['P3'] is False],
    'primary_min':min(v['primary_mean'] for v in pv.values()),'primary_max':max(v['primary_mean'] for v in pv.values()),
    'spread_max':max(v['spread'] for v in pv.values())}
# --- external replication
R={}; NAN={}
for ds,root in EXT.items():
    for f in glob.glob(f'{root}/results/{ds}/*/*/*/*.json'):
        d=json.load(open(f)); g=d['test_group'] if d['protocol']!='random' else 'random'
        R[(ds,d['detector'],d['protocol'],g)]=d['map50']
dets=['yolo11n','yolo11s','rtdetr-l']
def decomp(X):
    a=len(X); b=len(X[0]); gm=sum(map(sum,X))/(a*b)
    rm=[sum(r)/b for r in X]; cm=[sum(X[i][j] for i in range(a))/a for j in range(b)]
    ssg=b*sum((m-gm)**2 for m in rm); ssd=a*sum((m-gm)**2 for m in cm); sst=sum((x-gm)**2 for r in X for x in r)
    mse=(sst-ssg-ssd)/((a-1)*(b-1)); vg=max(0,(ssg/(a-1)-mse)/b); vd=max(0,(ssd/(b-1)-mse)/a); t=vg+vd+mse
    return {'site':100*vg/t,'model':100*vd/t,'residual':100*mse/t}
E={}
for ds in EXT:
    groups=sorted({k[3] for k in R if k[0]==ds and k[2]=='loso'}); e={'groups':groups}
    for det in dets:
        lo=[R[(ds,det,'loso',g)] for g in groups]
        e[det]={'random':R[(ds,det,'random','random')],'loso_mean':st.mean(lo),'loso_min':min(lo),'loso_max':max(lo),
                'loso':dict(zip(groups,lo))}
    e['E1_supported']=all(e[d]['random']>e[d]['loso_mean'] for d in dets)
    e['E2_all']=decomp([[R[(ds,d,'loso',g)] for d in dets] for g in groups])
    e['E2_yolo_only']=decomp([[R[(ds,d,'loso',g)] for d in dets[:2]] for g in groups])
    if ds=='cct':
        new=sorted({k[3] for k in R if k[0]==ds and k[2]=='frozen'}); e['new']=new
        for det in dets:
            lo=[R[(ds,det,'loso',g)] for g in groups]; fr=[R[(ds,det,'frozen',g)] for g in new]
            K=len(lo); p0=(K-1)/(K+1); n=len(fr); inside=sum(min(lo)<=x<=max(lo) for x in fr)
            below=sum(x<e[det]['random'] for x in fr)
            e[det].update(frozen=dict(zip(new,fr)),E3_inside=inside,E3_n=n,E3_nominal=p0,
                E3_p=sum(comb(n,k)*p0**k*(1-p0)**(n-k) for k in range(inside+1)),
                E4_below=below,E4_p=sum(comb(n,k) for k in range(below,n+1))/2**n,frozen_mean=st.mean(fr))
    E[ds]=e
N['external']=E
# RT-DETR-L on CCT: NaN epochs and best epoch per run
nan={}
for f in sorted(glob.glob(f"{G}/external_validation/training_logs/cct/rtdetr-l/s0/*/results.csv")):
    rows=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(open(f))]
    def fit(r):
        try: return 0.1*float(r['metrics/mAP50(B)'])+0.9*float(r['metrics/mAP50-95(B)'])  # Ultralytics fitness, which selects best.pt
        except ValueError: return -1
    best=max(range(len(rows)),key=lambda i: fit(rows[i]))
    first=next((int(float(r['epoch'])) for r in rows if r['train/giou_loss'].lower()=='nan'),None)
    nan[f.split('/')[-2]]={'epochs':len(rows),'first_nan_epoch':first,'best_epoch':int(float(rows[best]['epoch']))}
N['cct_rtdetr_nan']=nan
# --- forecast coverage: does the leave-one-site-out range of the primary model contain each new site?
lo,hi=N['durian_yolo11n_range']; K=8
dn={'Seremban':N['prospective']['seremban']['primary_mean'],'Bentong':N['prospective']['pahang']['primary_mean'],
    'Penang':N['prospective']['penang']['primary_mean'],'Tangkak':N['prospective']['johor']['primary_mean'],
    'Labis':N['prospective']['labis']['primary_mean'],'Sabah O1':N['sabah']['yolo11n:o1'],'Sabah O2':N['sabah']['yolo11n:o2']}
N['forecast']={'durian':{'range':[lo,hi],'nominal':(K-1)/(K+1),'sites':dn,'inside':sum(lo<=v<=hi for v in dn.values()),
               'below_random':sum(v<N['durian_random']['yolo11n'] for v in dn.values())},
               'cct':{'inside':E['cct']['yolo11n']['E3_inside'],'n':10,'nominal':9/11}}
json.dump(N,open(f'{G}/results_applied/summary_numbers.json','w'),indent=1,default=str)
print(json.dumps({k:N[k] for k in ['durian_ratio','durian_yolo11n_range','durian_farm_mean_range','durian_detector_maxdiff','sabah','forecast','prospective_totals','cct_rtdetr_nan']},indent=1))
for ds in E: print(ds,'E1',E[ds]['E1_supported'],'E2',E[ds]['E2_all'],'yolo',E[ds]['E2_yolo_only'])
for s in N['prospective']: print(s,N['prospective'][s])
