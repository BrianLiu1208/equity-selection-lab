"""Run after demo to check exported data and time boundaries."""
from models import ROOT, STOCKS, FEATURES, load, dataset, folds
import pandas as pd
import numpy as np
from unittest import TestCase,main


class Checks(TestCase):
    def setUp(self):
        self.prices = load(ROOT/'data/demo',STOCKS[:1])
        self.out = ROOT/'results/demo'

    def test_purge(self):
        for h in [5,10,20]:
            for year,tr,te,n in folds(dataset(self.prices,h)):
                self.assertLess(tr.end.max(),te.Date.min())
                self.assertEqual(n,h)

    def test_label(self):
        d = dataset(self.prices,5)
        a,q = [self.prices[s].Close for s in ['AAPL','QQQ']]
        self.assertEqual(d.end.max(),a.index[-1])
        self.assertAlmostEqual(d.excess.iloc[0],a.iloc[54]/a.iloc[49]-q.iloc[54]/q.iloc[49])

    def test_features(self):
        x = dataset(self.prices,5)
        self.prices['AAPL'].iloc[200:] *= 2
        y = dataset(self.prices,5)
        pd.testing.assert_frame_equal(x[FEATURES].iloc[:151],y[FEATURES].iloc[:151])

    def test_baseline(self):
        yearly = pd.read_csv(self.out/'06_yearly.csv')
        self.assertEqual(len(yearly),18)
        for h in (5,10,20):
            for year,tr,te,n in folds(dataset(self.prices,h)):
                v = yearly.query('h==@h and year==@year')
                base = int(tr.actual.mean()>.5)
                self.assertEqual(len(v),3)
                self.assertTrue((v.base_class==base).all())
                np.testing.assert_allclose(v.baseline,(te.actual==base).mean())

    def test_rank(self):
        r = pd.read_csv(self.out/'07_rankings.csv')
        self.assertTrue((r.train_end<r.Date).all())
        self.assertEqual(r.Date.nunique(),515)
        for _,g in r.groupby('Date'):
            self.assertEqual(set(g.symbol),set(STOCKS))
            self.assertEqual(g['rank'].tolist(),list(range(1,6)))
            self.assertTrue(g.score.is_monotonic_decreasing)


if __name__=='__main__':
    main(verbosity=2)
