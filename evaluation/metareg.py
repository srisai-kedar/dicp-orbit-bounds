import numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from evaluation.unified import GOLD, mission
rows=[]
for t,f in GOLD.items():
    d=pd.read_csv(f,usecols=['gold_sat','alt_km','adot_hat','f107_now','bstar','tau'])
    d=d[d.tau<1.5]; d['mission']=d.gold_sat.map(mission)
    for (ms),x in d.groupby('mission'):
        a=np.abs(x.adot_hat); a=a[a>0]
        rows.append(dict(test=t,mission=ms,n=len(x),alt=x.alt_km.mean(),sdlog=np.log(a).std(),medadot=a.median(),f107=x.f107_now.mean()))
c=pd.DataFrame(rows)
w=c.groupby('mission').apply(lambda x: pd.Series({k: np.average(x[k],weights=x.n) for k in ['alt','sdlog','medadot','f107']}))
pm=pd.read_csv('results/uni/per_mission.csv')
for o in ['DICP+bal|r500hdk+sg','DecLookup+bal|rolling+sg']:
    r=pm[(pm.o==o)&(pm.m=='KpLookup+bal|rolling+sg')].set_index('mission').join(w)
    print('\n',o); print(r[['ncl','gv','alt','sdlog','medadot','f107']].assign(ratio=np.exp(r.gv)).round(3).sort_values('gv').to_string())
    for k in ['alt','sdlog','f107']:
        X=r[k]; y=r.gv; wt=1/np.maximum(r.vgv,1e-4)
        from scipy.stats import spearmanr
        print(k,'spearman',np.round(spearmanr(X,y),3))
