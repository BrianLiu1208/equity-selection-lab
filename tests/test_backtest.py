import unittest
import tempfile
from backtest import HERE,read_inputs,metrics,simulate,diagnostics,allocation
import numpy as np
import pandas as pd


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,cls.r=read_inputs(HERE/'data/demo',HERE/'results/demo/07_rankings.csv')
        cls.sim=simulate(cls.p,cls.r)
        cls.grid,cls.main,cls.nav,cls.dd,cls.annual=metrics(cls.p.index,cls.sim)

    def test_grid(self):
        self.assertEqual(len(self.grid),120)
        self.assertEqual(len(self.grid.drop_duplicates(['offset','bps','strategy'])),120)

    def test_signal_delay(self):
        log=self.sim[-1]
        entry=log[log.signal.notna()]
        idx=self.p.index
        np.testing.assert_array_equal(idx.get_indexer(entry.signal)+1,idx.get_indexer(entry.execution))
        np.testing.assert_array_equal(np.diff(idx.get_indexer(entry.execution.unique())),5)

    def test_flat_cost_and_no_early_gain(self):
        p=self.p.iloc[:15].copy()
        p.iloc[:]=100.
        p.iloc[0]=10.
        _,v,_,_,_=simulate(p,self.r.iloc[:10])
        np.testing.assert_allclose(v[-1,:6],1)
        np.testing.assert_allclose(v[-1,12:18],.999/1.001)

    def test_switch(self):
        p=self.p.iloc[:15].copy()
        p.iloc[:]=100.
        r=self.r.iloc[:10].copy()
        r.iloc[5]=6-r.iloc[0]
        _,v,_,_,_=simulate(p,r)
        self.assertAlmostEqual(v[-1,14],(.999/1.001)**2)

    def test_qqq(self):
        self.assertAlmostEqual(self.nav.QQQ.iloc[-1],self.p.QQQ.iloc[-1]/self.p.QQQ.iloc[1]*.999/1.001)

    def test_portfolios(self):
        w=allocation(np.arange(1,6))
        np.testing.assert_allclose(w.sum(axis=1),1)
        np.testing.assert_allclose(w[4],[0,0,0,1/3,1/3,1/3])
        np.testing.assert_allclose(w[3],[0,.5,.5,0,0,0])

    def test_compounding(self):
        np.testing.assert_allclose((1+self.annual).prod(),self.nav.iloc[-1])
        self.assertTrue((self.dd<=0).all().all())

    def test_future_independence(self):
        p=self.p.copy()
        p.iloc[101:,1]*=2
        np.testing.assert_allclose(simulate(p,self.r)[1][:101],self.sim[1][:101])

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=HERE/'results/demo/07_rankings.csv'
            r=pd.read_csv(f)
            r.loc[0,'train_end']=r.loc[0,'Date']
            r.to_csv(tmp+'/bad.csv',index=False)
            with self.assertRaises(ValueError):
                read_inputs(HERE/'data/demo',tmp+'/bad.csv')

    def test_stage07(self):
        stats,_=diagnostics(self.p,self.r)
        for row in pd.read_csv(HERE/'results/demo/07_summary.csv').itertuples():
            self.assertAlmostEqual(stats.mean_5d_excess.iloc[:row.top_k].mean(),row.mean_5d_excess)


if __name__=='__main__':
    unittest.main(verbosity=2)
