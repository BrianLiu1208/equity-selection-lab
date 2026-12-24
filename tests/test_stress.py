import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from backtest import HERE,read_inputs
from engine import replay,retrain,random_paths,STOCKS,load,dataset
from statistics09 import bootstrap,attribution,rolling


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=HERE/'data/demo'
        cls.p,cls.r=read_inputs(f,HERE/'results/demo/07_rankings.csv')
        cls.nav=replay(cls.p,cls.r,True)

    def test_delay_and_cost(self):
        np.testing.assert_allclose(self.nav.iloc[1],1/1.001)
        self.assertAlmostEqual(self.nav['TSLA hold'].iloc[-1],self.p.TSLA.iloc[-1]/self.p.TSLA.iloc[1]*.999/1.001)

    def test_omit(self):
        r=self.r.drop(columns='TSLA')
        p=self.p.copy()
        p.iloc[5:,5]*=5
        np.testing.assert_allclose(replay(p,r),replay(self.p,r))

    def test_retrain(self):
        x=dataset(load(HERE/'data/demo',STOCKS),5)
        r=retrain(x,'TSLA')
        self.assertNotIn('TSLA',r)
        np.testing.assert_array_equal(np.sort(r.values,axis=1),np.tile(np.arange(1,5),(len(r),1)))

    def test_no_future(self):
        p=self.p.copy()
        p.iloc[45:,1]*=10
        np.testing.assert_allclose(self.nav.iloc[:45],replay(p,self.r,True).iloc[:45])

    def test_bootstrap(self):
        x=self.nav.copy()
        x['Bottom 1']=x.Equal
        b=bootstrap(x,200)
        np.testing.assert_array_equal(b[b.strategy=='Bottom 1'].p_two,1)
        self.assertTrue((b.p_holm>=b.p_two).all())

    def test_random(self):
        a,b=random_paths(self.p,self.r,self.nav,50)
        self.assertEqual(len(b),150)
        self.assertTrue(a.fraction_beaten.between(0,1).all())
        np.testing.assert_allclose(b.CAGR,random_paths(self.p,self.r,self.nav,50)[1].CAGR)

    def test_rolling(self):
        self.assertEqual(set(rolling(self.nav).months),{12})

    def test_attribution(self):
        ledger=(self.r.iloc[::5]==5).astype(int).assign(strategy='Bottom 1',execution=self.p.index[1:len(self.r)+1:5])
        a=attribution(self.nav,ledger)
        self.assertAlmostEqual(a.log_gap.sum(),np.log((self.nav['Bottom 1']/self.nav.Equal).iloc[-1]))


if __name__=='__main__':
    unittest.main(verbosity=2)
