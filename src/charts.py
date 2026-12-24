"""Recreate the README figure from aggregated results, without any market data."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


def plot(source,dest,label):
    metrics=pd.read_csv(source/'metrics.csv').set_index('strategy')
    loo=pd.read_csv(source/'loo.csv')
    b=loo[loo.strategy=='Bottom 1'].pivot(index='omitted',columns='mode',values='gap_vs_equal')
    b=b.reindex(['AAPL','MSFT','GOOGL','AMZN','TSLA'])
    navy='#162f4b'
    teal='#038274'
    orange='#c45426'
    fig,(a,c)=plt.subplots(1,2,figsize=(12,5.6))
    fig.subplots_adjust(top=.73,bottom=.19,left=.1,right=.96,wspace=.36)
    fig.text(.035,.91,'Equity selection   /   '+label,fontsize=11,color=teal,weight='bold')
    fig.text(.035,.815,'Returns, drawdowns and sensitivity to the stock universe',fontsize=19,weight='bold',color=navy)
    for ax in (a,c):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelcolor=navy)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='x',alpha=.18)
        ax.set_axisbelow(True)
        ax.axvline(0,color=navy,lw=.9)
    for i,(s,row) in enumerate(metrics.iterrows()):
        a.barh(i+.14,row.max_drawdown,color='#c9d5e1',height=.26)
        a.barh(i-.14,row.CAGR,color=teal if s!='Bottom 1' else orange,height=.26)
        for offset,val in [(-.14,row.CAGR),(.14,row.max_drawdown)]:
            a.text(val+(.015 if val>=0 else -.015),i+offset,f'{val:.1%}',ha='left' if val>=0 else 'right',va='center',fontsize=8.5,color=navy)
    a.set_xlim(min(metrics.max_drawdown.min(),metrics.CAGR.min())-.25,max(0,metrics.CAGR.max())+.27)
    a.set_yticks(range(len(metrics)),metrics.index)
    a.invert_yaxis()
    a.set_title('Maximum drawdown  /  CAGR',loc='left',color=navy,fontsize=12)
    for i,(_,row) in enumerate(b.iterrows()):
        c.plot([row.fixed,row.refit],[i,i],color='#bdcad3',lw=2)
        c.scatter(row.fixed,i,c=navy,s=60,zorder=3,label='Fixed ranks' if not i else None)
        c.scatter(row.refit,i,c=orange,s=60,zorder=3,label='Retrained' if not i else None)
    c.set_yticks(range(5),['No '+s for s in b.index])
    c.set_ylim(4.5,-.5)
    c.legend(loc='upper center',bbox_to_anchor=(.5,-.10),ncol=2,frameon=False,fontsize=9)
    c.set_title('Bottom 1 CAGR minus four-stock equal weight',color=navy,loc='left',fontsize=11)
    fig.text(.035,.03,'Next-close execution   /   Five-session rebalancing   /   10 bps per side',fontsize=9,color=navy)
    fig.savefig(dest/'comparison.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    repo=Path(__file__).resolve().parents[1]
    plot(repo/'evidence',repo/'docs','2017–2025')
