import unittest
import numpy as np
import pandas as pd
from additional_analysis import extra_metrics, settling_time, boundary_table


class AdditionalTests(unittest.TestCase):
    def setUp(self):
        t = np.linspace(0, 8, 801)
        self.data = pd.DataFrame(dict(t=t, x=0., v=0., theta=0., omega=0., z=-0.00015, slip=0.))
        self.row = dict(failed=False, interrupted=False, duration=8., push=0., push_start=2., push_duration=.12)

    def test_equilibrium(self):
        m=extra_metrics(self.data,self.row)
        self.assertTrue(m['full_stable'])
        self.assertAlmostEqual(m['full_settling_s'],0.)
        self.assertAlmostEqual(m['max_sink_mm'],.15)

    def test_angle_without_position(self):
        self.data['x']=self.data.t*.3
        self.data['v']=.3
        self.assertFalse(extra_metrics(self.data,self.row)['full_stable'])

    def test_failure_and_incomplete(self):
        self.assertFalse(extra_metrics(self.data,dict(self.row,failed=True))['full_stable'])
        self.assertFalse(extra_metrics(self.data.iloc[:10],self.row)['completed'])

    def test_after_push(self):
        m=extra_metrics(self.data,dict(self.row,push=5.))
        self.assertAlmostEqual(m['full_settling_s'],0.)

    def test_hold_time(self):
        t=self.data.t.to_numpy()
        self.assertTrue(np.isnan(settling_time(t,t>=7.8,0.,True)))

    def test_multiple_transitions(self):
        d=pd.DataFrame(dict(series=['angle']*4,controller=['PID']*4,value=['2','4','6','8'],completed=[True,False,True,False],stable=[True,False,True,False],full_stable=[False]*4))
        r=boundary_table(d)
        self.assertEqual(r.iloc[0].transitions.count('→'),3)

if __name__=='__main__':
    unittest.main()
