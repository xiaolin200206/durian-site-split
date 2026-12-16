import json, csv, statistics as st
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
G=str(Path(__file__).resolve().parents[2])
N=json.load(open(f'{G}/results_applied/summary_numbers.json'))
import os, sys
OUT=sys.argv[1] if len(sys.argv)>1 else 'figures_summary'; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':7.5,'axes.labelsize':7,
  'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,'axes.spines.top':False,'axes.spines.right':False,
  'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'pdf.fonttype':42})
BLUE,ORANGE,AQUA,YELLOW,MAG,GREEN='#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300'
INK,MUTED,GRID='#222222','#6b6b6b','#d9d9d9'
MM=1/25.4
def save(fig,name):
    fig.savefig(f'{OUT}/{name}.pdf',bbox_inches='tight'); fig.savefig(f'{OUT}/{name}.png',dpi=300,bbox_inches='tight'); plt.close(fig)
def plabel(ax,s): ax.text(-0.02,1.04,s,transform=ax.transAxes,fontsize=9,fontweight='bold',ha='right',va='bottom')

# ---------- Fig 1: design and timeline
fig=plt.figure(figsize=(183*MM,80*MM)); ax=fig.add_axes([0,0.12,0.42,0.88]); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,10)
plabel(ax,'a')
boxes=[(8.3,'Random image-level split','images of every site on both sides of the split;\nthe figure usually reported',GRID),
       (5.6,'Leave-one-site-out (LOSO)','each site held out of training, early stopping and\ncheckpoint selection; report mean and range across sites','#cde2fb'),
       (2.9,'New sites, frozen models','sites collected or released after the analysis; predictions,\nmodel hashes and test fingerprints locked before scoring','#9ec5f4')]
for y,t,s,c in boxes:
    ax.add_patch(FancyBboxPatch((0.4,y-1.05),9.2,2.1,boxstyle='round,pad=0.02,rounding_size=0.25',fc=c,ec='none'))
    ax.text(0.8,y+0.45,t,fontsize=7.5,fontweight='bold',va='center',color=INK); ax.text(0.8,y-0.35,s,fontsize=6.3,va='center',color=INK,linespacing=1.25)
for y0,y1 in [(7.2,6.7),(4.5,4.0)]: ax.annotate('',xy=(5,y1),xytext=(5,y0),arrowprops=dict(arrowstyle='-|>',color=MUTED,lw=0.8))
fig.text(0.01,0.03,'Applied to six datasets: durian orchards (8 farms + 5 prospective farms + 2 Sabah orchards),\nCCT-20 camera traps and RDD2022 road damage (pre-registered), GWHD 2021, BreaKHis, UCI HAR (retrospective)',fontsize=5.8,color=MUTED,va='bottom',linespacing=1.3)
ax2=fig.add_axes([0.63,0.24,0.36,0.68]); plabel(ax2,'b')
import datetime as dt
D=lambda s: dt.date.fromisoformat(s)
rows=[('Seremban (NS)',None,'2026-10-11','2026-10-15','2026-10-15'),
      ('Bentong (Pahang)','2026-10-27','2026-10-30','2026-11-02','2026-11-02'),
      ('Penang','2026-10-27','2026-11-06','2026-11-08','2026-11-08'),
      ('Tangkak (Johor)','2026-10-27','2026-11-19','2026-11-20','2026-11-20'),
      ('Labis (Johor)','2026-10-27','2026-11-27','2026-11-28','2026-11-28'),
      ('CCT-20 (10 new locations)','2026-11-09',None,'2026-11-09','2026-11-09'),
      ('RDD2022 (7 countries)','2026-11-09',None,'2026-11-09','2026-11-09')]
for i,(n,pre,vis,lock,score) in enumerate(rows):
    y=len(rows)-1-i
    pts=[d for d in (pre,vis,lock,score) if d]; ax2.plot([D(min(pts)),D(max(pts))],[y,y],color=GRID,lw=2,zorder=1)
    if pre: ax2.scatter(D(pre),y,marker='s',s=22,color=BLUE,zorder=3,label='pre-registration public' if i==1 else None)
    if vis: ax2.scatter(D(vis),y,marker='o',s=22,color=AQUA,zorder=3,label='site visited' if i==0 else None)
    ax2.scatter(D(score),y,marker='D',s=20,color=ORANGE,zorder=4,label='locked, then scored once' if i==0 else None)
    ax2.text(D('2026-10-08'),y,n,ha='right',va='center',fontsize=6.5)
ax2.set_yticks([]); ax2.spines['left'].set_visible(False); ax2.set_xlim(D('2026-10-08'),D('2026-12-02'))
import matplotlib.dates as mdates
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0,interval=2)); ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax2.set_ylim(-0.7,len(rows)-0.3); ax2.legend(loc='upper center',bbox_to_anchor=(0.3,-0.12),ncol=3,frameon=False,handletextpad=0.3,columnspacing=1)
ax2.set_title('Timeline of the confirmatory tests (2026)',loc='left',fontsize=7)
save(fig,'fig1')

# ---------- Fig 2: random split vs held-out unit across six datasets
main=list(csv.DictReader(open(f'{G}/results_clean/summary_main.csv',encoding='utf-8-sig')))
E=N['external']
panels=[('Durian orchards\nheld-out farm, mAP50',[(r['model'],float(r['item']),float(r['unit_level'])) for r in main if r['dataset']=='durian' and r['unit']=='farm']),
        ('CCT-20 camera traps*\nheld-out location, mAP50',[(d,E['cct'][d]['random'],E['cct'][d]['loso_mean']) for d in ['yolo11n','yolo11s','rtdetr-l']]),
        ('RDD2022 road damage*\nheld-out country, mAP50',[(d,E['rdd'][d]['random'],E['rdd'][d]['loso_mean']) for d in ['yolo11n','yolo11s','rtdetr-l']]),
        ('GWHD 2021 wheat\nheld-out session, mAP50',[(r['model'],float(r['item']),float(r['unit_level'])) for r in main if r['dataset']=='gwhd']),
        ('BreaKHis histopathology\nheld-out patient, accuracy',[(r['model'],float(r['item']),float(r['unit_level'])) for r in main if r['dataset']=='breakhis']),
        ('UCI HAR activity\nheld-out subject, macro F1',[(r['model'],float(r['item']),float(r['unit_level'])) for r in main if r['dataset']=='har'])]
order={'yolo11n':0,'yolo11s':1,'yolo11m':2,'yolo11l':3,'rtdetr-l':4,'frcnn-r50':5,'yolo11n-cls':0,'yolo11s-cls':1,'mlp256':0,'rf':1}
lab={'yolo11n':'Y11n','yolo11s':'Y11s','yolo11m':'Y11m','yolo11l':'Y11l','rtdetr-l':'RT-DETR','frcnn-r50':'F-RCNN','yolo11n-cls':'Y11n','yolo11s-cls':'Y11s','mlp256':'MLP','rf':'RF'}
fig,axs=plt.subplots(2,3,figsize=(183*MM,100*MM)); axs=axs.ravel()
for k,(ax,(t,data)) in enumerate(zip(axs,panels)):
    data=sorted(data,key=lambda x:order[x[0]])
    for i,(m,r,u) in enumerate(data):
        ax.plot([i,i],[u,r],color=GRID,lw=1.6,zorder=1)
        ax.scatter(i,r,s=18,facecolor='white',edgecolor=MUTED,lw=0.9,zorder=3,label='random split' if i==0 else None)
        ax.scatter(i,u,s=18,color=BLUE,zorder=3,label='held-out unit (mean)' if i==0 else None)
    ov=[100*(r-u)/r for _,r,u in data]
    ax.set_xticks(range(len(data))); ax.set_xticklabels([lab[m] for m,_,_ in data],rotation=0 if len(data)<6 else 30)
    ax.set_title(t,fontsize=6.8,loc='left'); ax.set_xlim(-0.6,len(data)-0.4); plabel(ax,'abcdef'[k])
    lo=min(u for _,_,u in data); hi=max(r for _,r,_ in data); pad=(hi-lo)*0.25+0.01
    ax.set_ylim(max(0,lo-pad),min(1.0,hi+pad))
    ax.text(0.03,0.02,f'lower by\n{min(ov):.0f}–{max(ov):.0f}%',transform=ax.transAxes,fontsize=6,color=INK,va='bottom')
    ax.grid(axis='y',color=GRID,lw=0.4); ax.set_axisbelow(True)
h,l=axs[0].get_legend_handles_labels()
fig.tight_layout(h_pad=2,rect=(0,0,1,0.95)); fig.legend(h,l,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(0.5,1.0))
save(fig,'fig2')

# ---------- Fig 3: variance decomposition
dec=N['decomp']
def f(x): 
    try: return float(x)
    except: return 0.0
rows=[('Durian (8 farms × 5 detectors × 5 seeds)',f(dec['durian']['unit']),f(dec['durian']['model']),f(dec['durian']['interaction']),f(dec['durian']['seed'])+f(dec['durian']['residual'])),
      ('CCT-20* (10 locations × 3 detectors)',E['cct']['E2_all']['site'],E['cct']['E2_all']['model'],0,E['cct']['E2_all']['residual']),
      ('   without RT-DETR-L (exploratory)',E['cct']['E2_yolo_only']['site'],E['cct']['E2_yolo_only']['model'],0,E['cct']['E2_yolo_only']['residual']),
      ('RDD2022* (7 countries × 3 detectors)',E['rdd']['E2_all']['site'],E['rdd']['E2_all']['model'],0,E['rdd']['E2_all']['residual']),
      ('GWHD 2021 (47 sessions × 2 detectors)',f(dec['gwhd']['unit']),f(dec['gwhd']['model']),0,f(dec['gwhd']['seed'])+f(dec['gwhd']['fold'])+f(dec['gwhd']['residual'])),
      ('BreaKHis (81 patients × 2 classifiers)',f(dec['breakhis']['unit']),f(dec['breakhis']['model']),0,f(dec['breakhis']['seed'])+f(dec['breakhis']['fold'])+f(dec['breakhis']['residual'])),
      ('UCI HAR (30 subjects × 2 classifiers)',f(dec['har']['unit']),f(dec['har']['model']),0,f(dec['har']['seed'])+f(dec['har']['fold'])+f(dec['har']['residual']))]
fig,ax=plt.subplots(figsize=(120*MM,52*MM))
cols=[BLUE,ORANGE,YELLOW,'#c8c8c8']; names=['held-out unit','model','unit × model','seed, fold and residual']
for i,(n,*v) in enumerate(rows):
    y=len(rows)-1-i; x=0
    for j,(val,c) in enumerate(zip(v,cols)):
        if val>0: ax.barh(y,val,left=x,color=c,height=0.62,edgecolor='white',lw=1,)
        x+=val
    ax.text(101,y,f'{v[0]:.0f} / {v[1]:.1f}',va='center',fontsize=6.3)
    ax.text(-1.5,y,n,ha='right',va='center',fontsize=6.3,style='italic' if n.startswith('   ') else 'normal')
ax.text(101,len(rows)-0.35,'unit / model (%)',fontsize=6.3,color=MUTED)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlim(0,100); ax.set_xlabel('Share of variance in per-unit score (%)')
from matplotlib.patches import Patch
ax.legend([Patch(color=c) for c in cols],names,loc='upper center',bbox_to_anchor=(0.5,-0.25),ncol=4,frameon=False,handlelength=1)
save(fig,'fig3')

# ---------- Fig 4: LOSO range as a forecast for new sites
fig,axs=plt.subplots(1,2,figsize=(183*MM,62*MM),gridspec_kw={'width_ratios':[1.42,1]})
ax=axs[0]; plabel(ax,'a')
farm=N['durian_farm_yolo11n']; fv=sorted(farm.values()); lo,hi=min(fv),max(fv)
ax.axhspan(lo,hi,color='#cde2fb',zorder=0,lw=0)
ax.scatter([0]*len(fv),fv,s=14,color=BLUE,zorder=3)
ax.axhline(N['durian_random']['yolo11n'],color=MUTED,ls='--',lw=0.9); ax.text(6.7,N['durian_random']['yolo11n']+0.008,'random split 0.428',ha='right',fontsize=6,color=MUTED)
pts=[('Seremban\nNS',N['prospective']['seremban']['primary_mean'],'*',ORANGE),('Bentong\nPahang',N['prospective']['pahang']['primary_mean'],'*',ORANGE),
     ('Penang\n',N['prospective']['penang']['primary_mean'],'*',ORANGE),('Tangkak\nJohor',N['prospective']['johor']['primary_mean'],'*',ORANGE),
     ('Labis\nJohor',N['prospective']['labis']['primary_mean'],'*',ORANGE),('Sabah\nO1',N['sabah']['yolo11n:o1'],'D',AQUA),('Sabah\nO2',N['sabah']['yolo11n:o2'],'D',AQUA)]
xs=[1.25,2.35,3.2,4.05,4.9,5.7,6.45]
for x,(n,v,mk,c) in zip(xs,pts):
    ax.scatter(x,v,marker=mk,s=70 if mk=='*' else 22,color=c,zorder=4,edgecolor='white',lw=0.5); ax.text(x,v+0.018,f'{v:.3f}',ha='center',fontsize=5.8)
ax.set_xticks([0]+xs); ax.set_xticklabels(['8 LOSO\nfarms']+[p[0] for p in pts],fontsize=5.3)
ax.set_ylabel('mAP50 (YOLO11n)'); ax.set_ylim(0,0.5); ax.set_xlim(-0.5,6.85)
F=N['forecast']['durian']; ax.set_title(f"Durian: {F['inside']} of {len(F['sites'])} new sites inside the LOSO range (nominal 78%)",loc='left',fontsize=6.8)
ax.axvline(0.65,color=GRID,lw=0.6)
ax=axs[1]; plabel(ax,'b')
c=E['cct']['yolo11n']; lv=sorted(c['loso'].values()); lo,hi=min(lv),max(lv)
ax.axhspan(lo,hi,color='#cde2fb',zorder=0,lw=0); ax.scatter([0]*len(lv),lv,s=14,color=BLUE,zorder=3)
ax.axhline(c['random'],color=MUTED,ls='--',lw=0.9); ax.text(0.9,c['random']+0.01,f"random split {c['random']:.3f}",ha='left',fontsize=6,color=MUTED)
fr=sorted(c['frozen'].items(),key=lambda x:x[1])
for i,(g,v) in enumerate(fr):
    inside=lo<=v<=hi
    ax.scatter(i+1.5,v,marker='*',s=60,color=ORANGE if inside else 'white',edgecolor=ORANGE,lw=0.8,zorder=4)
ax.set_xticks([0]+[i+1.5 for i in range(10)]); ax.set_xticklabels(['10 LOSO\nlocations']+[g.replace('loc','') for g,_ in fr],fontsize=5.5)
ax.set_xlabel('new camera location (ID)',fontsize=6.3); ax.axvline(0.75,color=GRID,lw=0.6)
ax.set_ylim(0.45,1.0); ax.text(10.9,0.47,'open stars: outside the range',ha='right',fontsize=5.8,color=MUTED); ax.set_xlim(-0.5,11.1); ax.set_ylabel('mAP50 (YOLO11n)')
ax.set_title(f"CCT-20 (pre-registered): {c['E3_inside']} of 10 inside (nominal 82%)",loc='left',fontsize=6.8)
save(fig,'fig4')

# ---------- Fig 5: what narrows the gap
grid=list(csv.DictReader(open(f'{G}/results_applied/table3_budget_grid.csv')))
cal=list(csv.DictReader(open(f'{G}/results_applied/table6_calibration.csv')))
fig,axs=plt.subplots(1,2,figsize=(150*MM,56*MM))
ax=axs[0]; plabel(ax,'a')
cmap={'1':'#9ec5f4','2':'#5598e7','4':'#2a78d6','7':'#104281'}
for k in ['1','2','4','7']:
    r=[x for x in grid if x['k']==k]; X=[float(x['train_images']) for x in r]; Y=[float(x['unseen_farm_mAP50']) for x in r]
    lo=[float(x['ci_lo']) for x in r]; hi=[float(x['ci_hi']) for x in r]
    ax.plot(X,Y,'-o',color=cmap[k],ms=3.5,lw=1.4,label=f'{k} farm'+('s' if k!='1' else ''))
    ax.vlines(X,lo,hi,color=cmap[k],lw=0.6)
ax.set_xscale('log'); ax.set_xticks([15,30,60,100,200,400,700]); ax.set_xticklabels(['15','30','60','100','200','400','700']); ax.minorticks_off(); ax.set_xlabel('training images (15, 50 or all per farm)'); ax.set_ylabel('unseen-farm mAP50 (YOLO11n)')
ax.set_title('Equal-length training (~2,000 iterations), 336 runs',loc='left',fontsize=6.8); ax.legend(frameon=False,loc='upper left')
ax.grid(color=GRID,lw=0.4); ax.set_axisbelow(True)
ax=axs[1]; plabel(ax,'b')
for arm,c,n in [('rt',ORANGE,'add to training, retrain'),('ft',BLUE,'fine-tune on them alone')]:
    r=[x for x in cal if x['arm']==arm]; X=[0,5,10,20,50]
    Y=[0]+[float(x['gain']) for x in r]; lo=[0]+[float(x['ci_lo']) for x in r]; hi=[0]+[float(x['ci_hi']) for x in r]
    ax.fill_between(range(5),lo,hi,color=c,alpha=0.15,lw=0); ax.plot(range(5),Y,'-o',color=c,ms=3.5,lw=1.4,label=n)
ax.axhline(0,color=MUTED,lw=0.7); ax.set_xticks(range(5)); ax.set_xticklabels(['0','5','10','20','~50\n(all)'])
ax.set_xlabel("labelled images from the new farm"); ax.set_ylabel('change in mAP50 (rest of farm)')
ax.set_title('Using a new farm\'s first labelled images',loc='left',fontsize=6.8); ax.legend(frameon=False,loc='lower right')
ax.grid(axis='y',color=GRID,lw=0.4); ax.set_axisbelow(True)
fig.tight_layout(); save(fig,'fig5')
print('ok')
