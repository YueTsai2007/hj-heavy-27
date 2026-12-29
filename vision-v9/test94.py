import unittest
from fusion94 import *

class Replay(unittest.TestCase):
    def test_replay(self):
        for k in ['f9e','09d']:
            d=dict(np.load(k+'93.npz'))
            z=d['z']
            out,p,log=run(d)
            t,c=classify(d)
            self.assertFalse(np.any(p&~d['base']))
            self.assertFalse(np.any(c&(t!='TRACK')))
            np.testing.assert_equal(out[t!='TRACK'],z[t!='TRACK'])
            self.assertTrue(np.isfinite(out[t=='TRACK']).all())
            for i in np.where(t=='TRACK')[0]:
                self.assertLessEqual(norm(project(d,out[i])[36]-project(d,z[i])[36]),.851)
                if t[i-1]!='TRACK':np.testing.assert_equal(out[i],z[i])
            for n in (400,530):
                short={j:v[:n] if len(v)==len(z) else v for j,v in d.items()}
                np.testing.assert_allclose(run(short)[0],out[:n],equal_nan=True)
    def test_gaps(self):
        d=dict(np.load('09d93.npz'))
        d['z'][600:605]=np.nan
        t,c=classify(d)
        self.assertFalse(c[600:607].any())
        self.assertFalse((t[600:606]=='TRACK').any())

if __name__=='__main__':unittest.main()
