"""StockLab 06 & 07. Synthetic or local CSV inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent / "outputs"
STOCKS = ['AAPL','MSFT','GOOGL','AMZN','TSLA']
FEATURES = 'Return_5d Return_20d RelStr_5d_vs_QQQ RelStr_20d_vs_QQQ RSI14 ATR_ratio Vol_20d QQQ_return_20d QQQ_above_ma50 QQQ_vol_20d'.split()


def generate(folder):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2017-01-02','2023-12-29')
    market = rng.normal(.0003,.01,len(dates))
    for symbol in ['QQQ'] + STOCKS:
        change = market if symbol == 'QQQ' else market + rng.normal(0,.016,len(dates))
        c = 100*np.exp(change.cumsum())
        pd.DataFrame(dict(Date=dates,Close=c,High=c*1.009,Low=c*.991)).to_csv(
            folder/f'{symbol}.csv', index=False)


def load(folder, stocks):
    prices = {}
    for symbol in ['QQQ'] + stocks:
        path = folder/f'{symbol}.csv'
        if not path.exists():
            raise FileNotFoundError(f'Missing {path}. See README.md')
        d = pd.read_csv(path,parse_dates=['Date']).set_index('Date').sort_index()
        if not isinstance(d.index,pd.DatetimeIndex) or d.index.hasnans or d.index.has_duplicates:
            raise ValueError(f'{symbol}: invalid or duplicate dates')
        d = d[['Close'] if symbol == 'QQQ' else ['Close','High','Low']].astype(float)
        if not np.isfinite(d.values).all() or (d<=0).any().any():
            raise ValueError(f'{symbol}: check prices')
        if symbol != 'QQQ' and ((d.High<d.Close)|(d.Low>d.Close)).any():
            raise ValueError(f'{symbol}: inconsistent OHLC')
        prices[symbol] = d
    start = max(d.index.min() for d in prices.values())
    end = min(d.index.max() for d in prices.values())
    calendar = prices['QQQ'].loc[start:end].index
    for s,d in prices.items():
        if not d.loc[start:end].index.equals(calendar):
            raise ValueError(f'{s}: trading dates differ from QQQ. Check missing rows.')
    if len(calendar)<100:
        raise ValueError('Insufficient overlapping dates')
    return {s:d.loc[calendar] for s,d in prices.items()}


def dataset(prices, h):
    q = prices['QQQ'].Close
    blocks = []
    for symbol,d in prices.items():
        if symbol == 'QQQ':
            continue
        c = d.Close
        x = pd.DataFrame(index=c.index)
        for n in [5,20]:
            x[f'Return_{n}d'] = c.pct_change(n)
            x[f'RelStr_{n}d_vs_QQQ'] = c.pct_change(n)-q.pct_change(n)
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        x['RSI14'] = (100*gain/(gain+loss)).where(gain+loss!=0,50)
        tr = pd.concat([d.High-d.Low,(d.High-c.shift()).abs(),(d.Low-c.shift()).abs()],axis=1).max(axis=1)
        x['ATR_ratio'] = tr.rolling(14).mean()/c
        x['Vol_20d'] = c.pct_change().rolling(20).std()
        x['QQQ_return_20d'] = q.pct_change(20)
        x['QQQ_above_ma50'] = (q>q.rolling(50).mean()).astype(int)
        x['QQQ_vol_20d'] = q.pct_change().rolling(20).std()
        x['symbol'] = symbol
        x['end'] = c.index.to_series().shift(-h)
        x['excess'] = c.shift(-h)/c - q.shift(-h)/q
        x['actual'] = (x.excess>0).astype(int)
        blocks.append(x.iloc[49:].dropna().reset_index())
    return pd.concat(blocks,ignore_index=True).sort_values(['Date','symbol'])


def folds(data):
    count = 0
    for year in sorted(data.Date.dt.year.unique()):
        test = data[data.Date.dt.year==year]
        pool = data[data.Date.dt.year.between(year-5,year-1)]
        train = pool[pool.end<test.Date.min()]
        if train.Date.dt.year.nunique()!=5:
            continue
        if train.actual.nunique()<2:
            raise ValueError(f'Single training class before {year}')
        count += 1
        yield year,train,test,len(pool)-len(train)
    if not count:
        raise ValueError('Need five training years and a test year after feature warmup.')


def run(source='demo',stage='both',folder=None):
    if source not in ('demo','raw') or stage not in ('06','07','both'):
        raise ValueError('Invalid source or stage')
    stocks = STOCKS[:1] if stage=='06' else STOCKS
    root = ROOT/'data'/source
    root.mkdir(exist_ok=True,parents=True)
    if source=='demo':
        generate(root)
    elif folder:
        root = Path(folder).expanduser()
    out = ROOT/'results'/source
    out.mkdir(parents=True,exist_ok=True)
    print('Source:',source,root,flush=True)
    if source=='demo':
        print('SYNTHETIC DATA ONLY')
    results = {}
    if stage!='07':
        prices = load(root,['AAPL'])
        scores, forecasts = [], []
        for h in (5,10,20):
            for year,tr,te,removed in folds(dataset(prices,h)):
                base = int(tr.actual.mean()>.5)
                baseline = (te.actual==base).mean()
                models = dict(LR=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42)),
                              RF=RandomForestClassifier(n_estimators=300,min_samples_leaf=5,random_state=42,n_jobs=2),
                              GB=GradientBoostingClassifier(random_state=42))
                for name,model in models.items():
                    model.fit(tr[FEATURES],tr.actual)
                    pred = model.predict(te[FEATURES])
                    acc = accuracy_score(te.actual,pred)
                    p,r,f,_ = precision_recall_fscore_support(te.actual,pred,average='binary',zero_division=0)
                    scores.append(dict(h=h,model=name,year=year,train_end=tr.end.max(),test_start=te.Date.min(),
                                       purged=removed,base_class=base,accuracy=acc,baseline=baseline,
                                       delta=acc-baseline,precision=p,recall=r,f1=f))
                    forecasts.append(te[['Date','end','actual','excess']].assign(h=h,model=name,prediction=pred))
                print('06',h,year,flush=True)
        yearly = pd.DataFrame(scores)
        results['06_yearly'] = yearly
        results['06_predictions'] = pd.concat(forecasts)
        results['06_summary'] = yearly.groupby(['h','model'],as_index=False)[
            ['accuracy','baseline','delta','precision','recall','f1']].mean().sort_values('delta',ascending=False)
    if stage!='06':
        panel = dataset(load(root,stocks),5)
        ranked = []
        for year,tr,te,removed in folds(panel):
            model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42))
            model.fit(tr[FEATURES],tr.actual)
            z = te[['Date','symbol','end','excess','actual']].copy()
            z['score'] = model.predict_proba(te[FEATURES])[:,1]
            z['rank'] = z.groupby('Date').score.rank(method='first',ascending=False).astype(int)
            ranked.append(z.assign(train_end=tr.end.max(),purged=removed))
        ranks = pd.concat(ranked).sort_values(['Date','rank'])
        results['07_rankings'] = ranks
        rows = []
        for k in [1,2,5]:
            daily = ranks[ranks['rank']<=k].groupby('Date').excess.mean()
            rows.append(dict(top_k=k,dates=len(daily),mean_5d_excess=daily.mean(),beat_qqq=(daily>0).mean()))
        results['07_summary'] = pd.DataFrame(rows)
    for key,table in results.items():
        table.to_csv(out/(key+'.csv'),index=False,encoding='utf-8-sig')
        if key.endswith('summary'):
            print(key,table.round(5).to_string(index=False),sep='\n')
    print('Saved:',out)
    return results
