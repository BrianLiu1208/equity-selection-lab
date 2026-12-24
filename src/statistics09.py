"""Paired time series diagnostics. All return columns are decimal fractions."""
import numpy as np
import pandas as pd

ACTIVE = ['Top 1','Top 2','Bottom 3','Bottom 1']


def bootstrap(nav, reps=5000, seed=1208):
    # Use cumulative sums of circular blocks to avoid allocating B x n paths.
    x = np.log(nav[ACTIVE]).diff().sub(np.log(nav.Equal).diff(),axis=0).iloc[1:].values
    n = len(x)
    rng = np.random.default_rng(seed)
    rows = []
    for length in (5,20,60):
        q,tail = divmod(n,length)
        cs = np.vstack([np.zeros(x.shape[1]),np.vstack([x,x]).cumsum(0)])
        starts = rng.integers(0,n,(reps,q))
        sums = cs[length:length+n]-cs[:n]
        boot = sums[starts].sum(axis=1)
        if tail:
            u = rng.integers(0,n,reps)
            boot += cs[u+tail]-cs[u]
        boot *= 252/n
        obs = x.mean(0)*252
        low,high = np.percentile(boot,[2.5,97.5],axis=0)
        prob = (1+(np.abs(boot-obs)>=np.abs(obs)).sum(0))/(reps+1)
        order = prob.argsort()
        adj = prob.copy()
        adj[order] = np.minimum(1,np.maximum.accumulate(prob[order]*np.arange(len(prob),0,-1)))
        for j,s in enumerate(ACTIVE):
            rows.append([s,length,obs[j],low[j],high[j],prob[j],adj[j],reps])
    return pd.DataFrame(rows,columns=['strategy','block','annual_log_gap','low95','high95','p_two','p_holm','reps'])


def rolling(nav):
    parts=[]
    for m in [12,24,36]:
        # Last observed close on or before each calendar anniversary.
        i=nav.index.searchsorted(nav.index-pd.DateOffset(months=m),side='right')-1
        ok=i>=0
        z=pd.DataFrame(nav.values[ok]/nav.values[i[ok]]-1,index=nav.index[ok],columns=nav.columns)
        z.insert(0,'months',m)
        parts.append(z)
    return pd.concat(parts).rename_axis('Date').reset_index()


def attribution(nav,ledger):
    trades=ledger[ledger.strategy=='Bottom 1'].copy()
    trades.index=pd.to_datetime(trades.execution)
    stocks=['AAPL','MSFT','GOOGL','AMZN','TSLA']
    w=trades[stocks].reindex(nav.index).ffill().shift()
    held=w.fillna(0).idxmax(axis=1)
    held=held.where(w.sum(axis=1)>0,'Cash')
    gap=np.log(nav['Bottom 1']/nav.Equal).diff().iloc[1:]
    return gap.groupby(held.iloc[1:]).agg(['size','sum']).rename(
        columns={'size':'days','sum':'log_gap'}).rename_axis('holding').reset_index()
