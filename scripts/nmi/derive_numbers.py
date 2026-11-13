"""Run from anywhere: python scripts/nmi/derive_numbers.py. Derive every number quoted in the NMI Analysis version from the released result files."""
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
# --- prospective
ps=json.load(open(f'{G}/results_applied/prospective_sites_summary.json'))
N['prospective']={s:{k:ps[s]['derived'][k] for k in ['primary_mean','spread','lowest_class','second_lowest_class','best_family','worst_family']} for s in ['seremban','pahang','penang']}
for s,f in [('seremban','prospective_per_model.csv'),('pahang','pahang_per_model.csv'),('penang','penang_per_model.csv')]:
    rows=rd(f'{G}/prospective/{f}'); d=defaultdict(lambda: defaultdict(list))
    for r in rows: d[r['family']][r['fold']].append(float(r['mAP50']))
    N['prospective'][s]['family_means']={fa:st.mean(st.mean(v) for v in folds.values()) for fa,folds in d.items()}
    N['prospective'][s]['yolo11n_set_range']=[min(st.mean(v) for v in d['yolo11n'].values()),max(st.mean(v) for v in d['yolo11n'].values())]
    N['prospective'][s]['n_images']=ps[s]['test_set']['images'] if 'test_set' in ps[s] else None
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
    'Penang':N['prospective']['penang']['primary_mean'],'Sabah O1':N['sabah']['yolo11n:o1'],'Sabah O2':N['sabah']['yolo11n:o2']}
N['forecast']={'durian':{'range':[lo,hi],'nominal':(K-1)/(K+1),'sites':dn,'inside':sum(lo<=v<=hi for v in dn.values()),
               'below_random':sum(v<N['durian_random']['yolo11n'] for v in dn.values())},
               'cct':{'inside':E['cct']['yolo11n']['E3_inside'],'n':10,'nominal':9/11}}
json.dump(N,open(f'{G}/results_applied/nmi_numbers.json','w'),indent=1,default=str)
print(json.dumps({k:N[k] for k in ['durian_ratio','durian_yolo11n_range','durian_farm_mean_range','durian_detector_maxdiff','sabah','forecast','cct_rtdetr_nan']},indent=1))
for ds in E: print(ds,'E1',E[ds]['E1_supported'],'E2',E[ds]['E2_all'],'yolo',E[ds]['E2_yolo_only'])
for s in N['prospective']: print(s,N['prospective'][s])
