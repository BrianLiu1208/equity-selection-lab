"""Stage 08 | Historical ranking replay. No downloads or model fitting."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent / "outputs"
NAMES = ['QQQ','AAPL','MSFT','GOOGL','AMZN','TSLA']
STRATEGIES = ['QQQ','Equal','Top 1','Top 2','Bottom 3','Bottom 1']
COSTS = [0,5,10,20]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read_inputs(prices, ranking):
    series = []
    for s in NAMES:
        f = prices/(s+'.csv')
        a = pd.read_csv(f, usecols=['Date','Close'],parse_dates=['Date']).set_index('Date').sort_index()
        require(a.index.is_unique and not a.index.hasnans, f'Invalid dates in {f}')
        series.append(a.Close.astype(float).rename(s))
    p = pd.concat(series,axis=1).sort_index()
    r = pd.read_csv(ranking, usecols=['Date','symbol','rank','train_end'],
                    parse_dates=['Date','train_end'])
    require(len(r)>0 and (r.train_end<r.Date).all(),'Training overlaps signal dates')
    ranks = r.pivot(index='Date',columns='symbol',values='rank').sort_index()
    require(set(ranks.columns)==set(NAMES[1:]), 'Expected all five Stage 07 stocks')
    ranks = ranks[NAMES[1:]]
    require((np.sort(ranks.values,axis=1)==np.arange(1,6)).all(), 'Missing or invalid ranks')
    p = p.loc[ranks.index[0]:].iloc[:len(ranks)+5]
    require(len(p)==len(ranks)+5 and p.index[:-5].equals(ranks.index),
            'Expected consecutive trading dates and five extra price rows after the last signal')
    require(np.isfinite(p.values).all() and (p.values>0).all(),'Missing or invalid Close')
    return p, ranks


def allocation(rank):
    w = np.zeros((6,6))
    w[0,0] = 1
    w[1:,1:] = [np.ones(5)/5,rank==1,(rank<=2)/2,(rank>=3)/3,rank==5]
    return w


def trade(old, target, rate):
    # Solve NAV_after = NAV_before - rate * sum(abs(trade)), NAV_before = 1.
    left = np.ones(len(old))
    for _ in range(8):
        delta = target*left[:,None]-old
        left = 1-rate*np.abs(delta).sum(axis=1)
    return left, delta


def simulate(p, ranks):
    # A row represents one combination of entry offset, fee and strategy.
    configs = pd.MultiIndex.from_product([range(5),COSTS,STRATEGIES],
                     names=['offset','bps','strategy']).to_frame(index=False)
    offsets = configs.offset.to_numpy()
    rates = configs.bps.to_numpy()/10000
    n = len(configs)
    wealth = np.ones((len(p),n))
    w = np.zeros((n,6))
    volume = np.zeros(n)
    costs = np.zeros(n)
    orders = []
    closes = p.values
    for t in range(1,len(p)):
        grown = w*(closes[t]/closes[t-1])
        factor = 1-w.sum(axis=1)+grown.sum(axis=1)
        wealth[t] = wealth[t-1]*factor
        w = grown/factor[:,None]
        exit_day = t==len(p)-1
        if exit_day:
            pick = np.arange(n)
            goals = np.zeros_like(w)
        elif t<=len(ranks):
            pick = np.flatnonzero(offsets==(t-1)%5)
            goals = np.tile(allocation(ranks.iloc[t-1].values),(len(COSTS),1))
        else:
            continue
        left, delta = trade(w[pick],goals,rates[pick])
        gross = np.abs(delta).sum(axis=1)
        volume[pick] += gross
        paid = gross*rates[pick]*wealth[t,pick]
        costs[pick] += paid
        for j in np.flatnonzero((offsets[pick]==0)&(rates[pick]==.001)):
            i = pick[j]
            orders.append([None if exit_day else p.index[t-1],p.index[t],STRATEGIES[i%6],
                           wealth[t,i],gross[j],paid[j],wealth[t,i]*left[j],*goals[j]])
        wealth[t,pick] *= left
        w[pick] = goals
    ledger = pd.DataFrame(orders,columns=['signal','execution','strategy','pre_nav',
                'gross_traded_fraction','fee','post_nav']+NAMES)
    return configs,wealth,volume,costs,ledger


def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>1e-12)


def metrics(index,simulation):
    cfg,v,vol,fees,_ = simulation
    years = (index[-1]-index[0]).days/365.25
    ret = v[1:]/v[:-1]-1
    dd = v/np.maximum.accumulate(v,axis=0)-1
    active = ret-ret[:,(np.arange(v.shape[1])//6)*6]
    cagr = v[-1]**(1/years)-1
    result = cfg.assign(total_return=v[-1]-1,CAGR=cagr,ann_vol=ret.std(0,ddof=1)*np.sqrt(252),
        Sharpe=ratio(ret.mean(0),ret.std(0,ddof=1))*np.sqrt(252),
        Sortino=ratio(ret.mean(0),np.sqrt(np.mean(np.minimum(ret,0)**2,axis=0)))*np.sqrt(252),
        max_drawdown=dd.min(0),Calmar=ratio(cagr,-dd.min(0)),
        info_ratio=ratio(active.mean(0),active.std(0,ddof=1))*np.sqrt(252),
        turnover_pa=vol/(2*years),fees_per_initial_unit=fees)
    primary = (cfg.offset==0)&(cfg.bps==10)
    nav = pd.DataFrame(v[:,primary],index=index,columns=STRATEGIES)
    draw = pd.DataFrame(dd[:,primary],index=index,columns=STRATEGIES)
    annual = (1+nav.pct_change().fillna(0)).groupby(index.year).prod()-1
    annual.index.name='year'
    return result, result[primary],nav,draw,annual


def diagnostics(p,ranks):
    # Forward returns are used only here, after simulation.
    fwd = (p.shift(-5)/p-1).loc[ranks.index]
    excess = fwd[NAMES[1:]].sub(fwd.QQQ,axis=0)
    by_rank = pd.DataFrame({i:excess.where(ranks==i).sum(axis=1) for i in range(1,6)})
    stats = pd.DataFrame({'mean_5d_excess':by_rank.mean(),'beat_qqq':(by_rank>0).mean()})
    stats.index.name='rank'
    freq = pd.DataFrame([((ranks.iloc[::5]==i).mean()) for i in range(1,6)],index=range(1,6))
    freq.index.name='rank'
    return stats,freq
