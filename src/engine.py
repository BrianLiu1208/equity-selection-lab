import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from backtest import NAMES,trade,require
from models import load,dataset,folds,FEATURES

STOCKS=NAMES[1:]
LABELS=['Equal','Top 1','Top 2','Bottom 3','Bottom 1']


def retrain(panel,omit):
    scores=[]
    sub=panel[panel.symbol!=omit].copy()
    for year,tr,te,_ in folds(sub):
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42))
        model.fit(tr[FEATURES],tr.actual)
        scores.append(te[['Date','symbol']].assign(prob=model.predict_proba(te[FEATURES])[:,1]))
    z=pd.concat(scores).pivot(index='Date',columns='symbol',values='prob')
    return z.rank(axis=1,method='first',ascending=False).astype(int)


def replay(p,r,full=False):
    """t is a signal index. The entry is t+1 and exit is at the final available close."""
    names=LABELS+(['QQQ','TSLA hold'] if full else [])
    w=np.zeros((len(names),6))
    v=np.ones((len(p),len(names)))
    px=p.to_numpy()
    loc=[NAMES.index(s) for s in r.columns]
    for t in range(1,len(p)):
        grown=w*(px[t]/px[t-1])
        factor=1-w.sum(1)+grown.sum(1)
        v[t]=v[t-1]*factor
        w=grown/factor[:,None]
        target=np.zeros_like(w)
        if t<=len(r) and (t-1)%5==0:
            order=np.array(loc)[np.argsort(r.iloc[t-1].values)]
            for j,idx in enumerate([order,order[:1],order[:2],order[-3:],order[-1:]]):
                target[j,idx]=1/len(idx)
            if full:
                target[-2,0]=target[-1,-1]=1
        elif t!=len(p)-1:
            continue
        left,_=trade(w,target,np.full(len(w),.001))
        v[t]*=left
        w=target
    return pd.DataFrame(v,index=p.index,columns=names)


def performance(v):
    years=(v.index[-1]-v.index[0]).days/365.25
    d=v.pct_change().iloc[1:]
    c=v.iloc[-1]**(1/years)-1
    return pd.DataFrame(dict(CAGR=c,gap_vs_equal=c-c.Equal,Sharpe=d.mean()/d.std()*np.sqrt(252),
                             max_drawdown=(v/v.cummax()-1).min())).rename_axis('strategy').reset_index()


def leave_one_out(folder,p,r):
    panel=dataset(load(folder,STOCKS),5)
    rows=[]
    for s in STOCKS:
        print('Omit',s,flush=True)
        fixed=r.drop(columns=s)
        new=retrain(panel,s)
        require(new.index.equals(r.index),'Stage 07 training dates differ')
        for mode,table in [('fixed',fixed),('refit',new)]:
            rows.append(performance(replay(p,table)).assign(omitted=s,mode=mode))
    return pd.concat(rows,ignore_index=True)


def random_paths(p,r,nav,n,seed=1208):
    # Simulate by interval. Between execution dates quantities remain unchanged.
    rng=np.random.default_rng(seed)
    dates=np.r_[np.arange(1,len(r)+1,5),len(p)-1]
    prices=p[STOCKS].values[dates]
    cmp=[]; paths=[]
    years=(p.index[-1]-p.index[0]).days/365.25
    for k,labels in [(1,['Top 1','Bottom 1']),(2,['Top 2']),(3,['Bottom 3'])]:
        v=np.ones(n)
        old=np.zeros((n,5))
        for growth in prices[1:]/prices[:-1]:
            perm=rng.random((n,5)).argsort(axis=1)
            w=np.zeros_like(old)
            w[np.arange(n)[:,None],perm[:,:k]]=1/k
            left,_=trade(old,w,.001)
            gross=w*growth
            v*=left*gross.sum(1)
            old=gross/gross.sum(1)[:,None]
        c=(v*.999)**(1/years)-1
        paths.append(pd.DataFrame(dict(k=k,path=np.arange(n),CAGR=c)))
        for s in labels:
            obs=nav[s].iloc[-1]**(1/years)-1
            cmp.append([s,k,obs,*np.percentile(c,[5,50,95]),(c<obs).mean(),(1+(c>=obs).sum())/(n+1)])
    return pd.DataFrame(cmp,columns=['strategy','k','CAGR','q05','median','q95','fraction_beaten','tail_fraction']),pd.concat(paths)


def diagnostics(folder,p,r,nav):
    q=load(folder,STOCKS)['QQQ'].Close
    direction=q>=q.rolling(200).mean()
    vol=q.pct_change().rolling(20).std()*np.sqrt(252)
    ret=nav.pct_change().iloc[1:]
    rows=[]
    for kind,flags in [('trend',direction),('volatility',vol>=.25)]:
        groups=flags.shift(1).reindex(ret.index)
        for flag,part in ret.groupby(groups):
            for s in part.columns:
                rows.append([kind,flag,s,len(part),part[s].mean(),(part[s]-part.Equal).mean()])
    regimes=pd.DataFrame(rows,columns=['state','flag','strategy','days','mean_daily','daily_gap'])
    rank_price=p[STOCKS]
    ic=pd.DataFrame(index=r.index)
    for label,start in [('signal',0),('execution',1)]:
        f=rank_price.shift(-5-start)/rank_price.shift(-start)-1
        y=f.reindex(r.index).rank(axis=1)
        ic[label]=(-r).corrwith(y,axis=1)
    return regimes,ic.rename_axis('Date').reset_index()
