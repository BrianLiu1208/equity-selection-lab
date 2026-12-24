"""Run the entire study on generated prices or user-supplied historical prices."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import models
import backtest as bt
from engine import replay,performance,leave_one_out,random_paths,diagnostics
from statistics09 import attribution,rolling,bootstrap


def run(folder=None):
    mode='raw' if folder else 'demo'
    prices=Path(folder).expanduser().resolve() if folder else models.ROOT/'data/demo'
    out=models.ROOT/'results'/mode
    models.run(mode,folder=prices)
    p,r=bt.read_inputs(prices,out/'07_rankings.csv')
    simulation=bt.simulate(p,r)
    grid,main,nav,draw,annual=bt.metrics(p.index,simulation)
    v=replay(p,r,True)
    np.testing.assert_allclose(v[bt.STRATEGIES],nav,atol=1e-10,rtol=1e-10)
    stats,freq=bt.diagnostics(p,r)
    regimes,ic=diagnostics(prices,p,r,v)
    loo=leave_one_out(prices,p,r)
    comparison,paths=random_paths(p,r,v,2000)
    results=dict(scenarios=grid,metrics=performance(v),nav=v.reset_index(),
                 drawdown=draw.reset_index(),annual=annual.reset_index(),trades=simulation[-1],
                 bootstrap=bootstrap(v),attribution=attribution(v,simulation[-1]),rolling=rolling(v),
                 loo=loo,rank_stats=stats.reset_index(),rank_frequency=freq.reset_index(),
                 random_summary=comparison,random_paths=paths,rank_ic=ic,regimes=regimes)
    for key,value in results.items():
        value.to_csv(out/(key+'.csv'),index=False)
    from charts import plot
    plot(out,out,'Synthetic demo' if not folder else 'Local price history')
    print(results['metrics'].round(4).to_string(index=False))
    print('Analysis saved to',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prices',type=Path,help='Directory containing all six CSVs')
    run(parser.parse_args().prices)
